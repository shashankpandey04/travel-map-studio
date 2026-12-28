"""Core travel video renderer adapted from travel_video.py for concurrent async jobs."""
import colorsys
import importlib.util
import json
import math
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import requests
except ImportError:
    requests = None

Image.MAX_IMAGE_PIXELS = None
CACHE = Path(os.getenv("TRAVEL_CACHE_DIR", str(Path.home() / ".travel_timeline")))
NE = "https://raw.githubusercontent.com/nvkelso/"
FILES = {
    "gray.tif": NE + "natural-earth-raster/master/10m_rasters/GRAY_HR_SR/GRAY_HR_SR.tif",
    **{
        f"{k}.json": NE + f"natural-earth-vector/master/geojson/ne_10m_{v}.geojson"
        for k, v in [
            ("places", "populated_places_simple"),
            ("rivers", "rivers_lake_centerlines"),
            ("lakes", "lakes"),
        ]
    },
}
W, H, FPS = 1080, 1920, 30
PALETTE = [
    "#ff3b5c", "#ffd60a", "#19e68c", "#22c8ff", "#b060ff", "#ff8a1f", "#ff4fd8",
    "#a6ff2e", "#4d7cff", "#18f0e0", "#ffffff", "#ff6b4a", "#d9a6ff", "#fff07a",
]

_DOWNLOAD_LOCK = threading.Lock()
_ENCODER_LOCK = threading.Lock()
_CACHED_ENCODER = None


def _download_one(name, url, say, retries=6, timeout=45):
    dest = CACHE / name
    part = CACHE / f"{name}.part"
    if dest.exists() and dest.stat().st_size > 0:
        return

    for attempt in range(1, retries + 1):
        try:
            say(f"Downloading {name} ({attempt}/{retries})")
            if requests is not None:
                headers = {"User-Agent": "Mozilla/5.0"}
                existing = part.stat().st_size if part.exists() else 0
                if existing:
                    headers["Range"] = f"bytes={existing}-"
                with requests.Session() as sess:
                    with sess.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                        resp.raise_for_status()
                        mode = "ab" if existing and resp.status_code == 206 else "wb"
                        if mode == "wb" and part.exists():
                            part.unlink()
                        with open(part, mode) as out:
                            for chunk in resp.iter_content(chunk_size=2 * 1024 * 1024):
                                if chunk:
                                    out.write(chunk)
            else:
                import urllib.request

                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:
                    while True:
                        chunk = resp.read(2 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)

            part.replace(dest)
            return
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed to download {name} after {retries} attempts: {exc}") from exc
            wait = min(20, 1.5 * attempt)
            say(f"Retry {name} in {wait:.1f}s ({exc})")
            time.sleep(wait)


def download(say):
    with _DOWNLOAD_LOCK:
        CACHE.mkdir(exist_ok=True)
        missing = [
            (n, u)
            for n, u in FILES.items()
            if not (CACHE / n).exists() or (CACHE / n).stat().st_size == 0
        ]
        if not missing:
            return
        small = [(n, u) for n, u in missing if n != "gray.tif"]
        large = [(n, u) for n, u in missing if n == "gray.tif"]
        if small:
            with ThreadPoolExecutor(max_workers=min(4, len(small))) as pool:
                futs = [pool.submit(_download_one, n, u, say) for n, u in small]
                for f in as_completed(futs):
                    f.result()
        for n, u in large:
            _download_one(n, u, say)


def point(s):
    return tuple(map(float, re.findall(r"-?\d+(?:\.\d+)?", s)[:2]))


def stamp(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def km_between(a, b):
    p = math.radians
    h = (
        math.sin(p(b[0] - a[0]) / 2) ** 2
        + math.cos(p(a[0])) * math.cos(p(b[0])) * math.sin(p(b[1] - a[1]) / 2) ** 2
    )
    return 12742 * math.asin(min(1, math.sqrt(h)))


def units(lat, lon):
    lat = np.clip(lat, -80, 80)
    return np.asarray(lon, float), -np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))


def _extract_point(val):
    if isinstance(val, dict):
        val = val.get("latLng", "")
    return point(str(val))


def load(path, year):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        raw_segs = data
    elif isinstance(data, dict) and "semanticSegments" in data:
        raw_segs = data["semanticSegments"]
    else:
        raise ValueError("This needs a Timeline.json exported from Google Maps (Android or iOS).")
    segs = [s for s in raw_segs if isinstance(s, dict) and s.get("startTime", "").startswith(str(year))]
    acts, pts = [], []
    for s in segs:
        a = s.get("activity")
        if a and a.get("start") and a.get("end"):
            p, q = _extract_point(a["start"]), _extract_point(a["end"])
            raw_dist = a.get("distanceMeters")
            km = float(raw_dist) / 1000 if raw_dist is not None else km_between(p, q)
            raw_type = (a.get("topCandidate", {}).get("type") or "").upper().replace(" ", "_")
            acts.append(
                dict(
                    t0=stamp(s["startTime"]),
                    t1=stamp(s["endTime"]),
                    iso=s["startTime"][:10],
                    a=p,
                    b=q,
                    km=km,
                    type=raw_type,
                )
            )
        t_start = stamp(s["startTime"]) if s.get("timelinePath") else None
        for p in s.get("timelinePath", []):
            if "time" in p:
                pt_time = stamp(p["time"])
            elif "durationMinutesOffsetFromStartTime" in p and t_start is not None:
                pt_time = t_start + float(p["durationMinutesOffsetFromStartTime"]) * 60.0
            else:
                continue
            pts.append((pt_time, _extract_point(p["point"])))
    if not acts:
        raise ValueError(f"No journeys found for {year}.")
    acts.sort(key=lambda x: x["t0"])
    pts.sort()
    clean, i = [], 0
    while i < len(pts):
        if clean and km_between(clean[-1][1], pts[i][1]) > 40:
            t, here = clean[-1]
            j = i
            while j < len(pts) and pts[j][0] - t < 5400 and km_between(here, pts[j][1]) > 5:
                j += 1
            if j < len(pts) and pts[j][0] - t < 5400:
                i = j
                continue
        clean.append(pts[i])
        i += 1
    return acts, clean


def events(acts, pts):
    times = np.array([p[0] for p in pts])

    def route(x0, x1):
        i, j = np.searchsorted(times, [x0["t0"], x1["t1"]])
        return [x0["a"]] + [pts[k][1] for k in range(i, j)] + [x1["b"]]

    chains = []
    for x in acts:
        if x["km"] >= 15 or x["type"] in ("IN_TRAIN", "FLYING"):
            last = chains[-1][-1] if chains else None
            if last and x["t0"] - last["t1"] < 8 * 3600 and km_between(last["b"], x["a"]) < 100:
                chains[-1].append(x)
            else:
                chains.append([x])
    out, used, days = [], set(), {}
    for c in chains:
        inside = [x for x in acts if c[0]["t0"] <= x["t0"] <= c[-1]["t1"]]
        km = sum(x["km"] for x in inside)
        if km >= 50:
            used.update(map(id, inside))
            out.append(dict(t=c[0]["t0"], iso=c[0]["iso"], km=km, trip=True, parts=[route(c[0], c[-1])]))
    for x in acts:
        if id(x) not in used:
            days.setdefault(x["iso"], []).append(x)
    for g in days.values():
        out.append(
            dict(
                t=g[0]["t0"],
                iso=g[0]["iso"],
                km=sum(x["km"] for x in g),
                trip=False,
                parts=[route(x, x) for x in g],
            )
        )
    out.sort(key=lambda e: e["t"])
    trips = local = 0
    for e in out:
        if e["trip"]:
            h = PALETTE[trips] if trips < len(PALETTE) else None
            e["col"] = (
                tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))
                if h
                else tuple(int(255 * c) for c in colorsys.hsv_to_rgb(trips * 0.618 % 1, 0.75, 1))
            )
            e["off"] = ((trips % 5 - 2) * 4, (trips % 3 - 1) * 3)
            trips += 1
        else:
            h = PALETTE[local % 10]
            e["col"], e["off"] = tuple(int(h[i : i + 2], 16) for i in (1, 3, 5)), (0, 0)
            local += 1
    return out


def geometry(ev):
    for e in ev:
        e["xy"], e["cum"], total, seen = [], [], 0, []
        for part in e["parts"]:
            a = np.stack(units([p[0] for p in part], [p[1] for p in part]), 1)
            line, at = [a[0]], [total]
            for p0, p1, g0, g1 in zip(a[:-1], a[1:], part[:-1], part[1:]):
                v = p1 - p0
                length = np.hypot(*v)
                if length > 8:
                    side = np.array([-v[1], v[0]]) * 0.07
                    new = [p0 + v * t + side * 4 * t * (1 - t) for t in np.linspace(0, 1, 40)[1:]]
                else:
                    new = [p1]
                for q in new:
                    total += np.hypot(*(q - line[-1]))
                    line.append(q)
                    at.append(total)
            seen += [(part[i], a_) for i, a_ in zip(range(len(part)), np.linspace(at[0], total, len(part)))]
            e["xy"].append(np.array(line))
            e["cum"].append(np.array(at))
        e["len"] = max(total, 1e-9)
        e["seen"] = [(p, d / e["len"]) for p, d in seen]


def view(points, minimum):
    (x0, y0), (x1, y1) = points.min(0), points.max(0)
    w = max(minimum, (x1 - x0) / 0.62, (y1 - y0) / 0.62 * W / H)
    return (x0 + x1) / 2, (y0 + y1) / 2 - w * H / W * 0.09, math.log(w)


def basemap(x0, y0, x1, y1):
    R = min(110, math.sqrt(30e6 / ((x1 - x0) * (y1 - y0))))
    w, h = int((x1 - x0) * R), int((y1 - y0) * R)
    lon = x0 + (np.arange(w) + 0.5) / R
    lat = np.degrees(2 * np.arctan(np.exp(np.radians(-(y0 + (np.arange(h) + 0.5) / R)))) - np.pi / 2)

    def sample(path):
        img = np.array(Image.open(path))
        ppd = img.shape[1] / 360
        left, top = max(0, int((x0 + 180) * ppd) - 4), max(0, int((90 - lat[0]) * ppd) - 4)
        crop = img[top : int((90 - lat[-1]) * ppd) + 5, left : int((x1 + 180) * ppd) + 5]
        mx = ((lon + 180) * ppd - 0.5 - left).astype(np.float32)
        my = ((90 - lat) * ppd - 0.5 - top).astype(np.float32)
        return cv2.remap(
            crop,
            np.tile(mx, (h, 1)),
            np.tile(my[:, None], (1, w)),
            cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)

    spec = importlib.util.find_spec("mpl_toolkits.basemap_data")
    if not spec:
        raise RuntimeError("Missing map package. Run: pip install basemap-data")
    colour = sample(Path(list(spec.submodule_search_locations)[0]) / "bmng.jpg")
    relief = sample(CACHE / "gray.tif")
    detail = (relief + 20) / (cv2.GaussianBlur(relief, (0, 0), max(2, R / 8)) + 20)
    land = cv2.GaussianBlur((colour[..., 2] < colour[..., 0] * 1.25).astype(np.float32), (0, 0), 3)
    colour *= (1 + (np.clip(detail, 0.55, 1.5) - 1) * 0.9 * land)[..., None]
    img = np.clip((colour - 90) * 1.12 + 92, 0, 255).astype(np.uint8)
    for name, fill in (("rivers", False), ("lakes", True)):
        for ft in json.loads((CACHE / f"{name}.json").read_text("utf-8"))["features"]:
            g = ft["geometry"]
            if not g:
                continue
            c, t = g["coordinates"], g["type"]
            for part in ([c] if t in ("LineString", "Polygon") else c):
                if t == "Polygon":
                    part = c[0]
                elif t == "MultiPolygon":
                    part = part[0]
                a = np.array(part)[:, :2]
                if a[:, 0].max() < x0 or a[:, 0].min() > x1:
                    continue
                u = np.stack(units(a[:, 1], a[:, 0]), 1)
                p = ((u - (x0, y0)) * R * 8).astype(np.int32)
                if fill:
                    cv2.fillPoly(img, [p], (36, 66, 104), cv2.LINE_AA, 3)
                else:
                    cv2.polylines(img, [p], False, (52, 82, 112), 2, cv2.LINE_AA, 3)
    return img, R


def font(size, serif=False):
    names = (
        ["georgiab.ttf", "Georgia Bold.ttf", "DejaVuSerif-Bold.ttf"]
        if serif
        else ["arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"]
    )
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def _detect_encoder(ffmpeg_exe):
    global _CACHED_ENCODER
    with _ENCODER_LOCK:
        if _CACHED_ENCODER is not None:
            return list(_CACHED_ENCODER)

        try:
            out = subprocess.check_output(
                [ffmpeg_exe, "-hide_banner", "-encoders"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            out = ""

        candidates = []
        if "h264_nvenc" in out:
            candidates.append(["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21"])
        if "h264_qsv" in out:
            candidates.append(["-c:v", "h264_qsv", "-global_quality", "21"])
        if "h264_amf" in out:
            candidates.append(["-c:v", "h264_amf", "-quality", "speed"])

        for args in candidates:
            probe = subprocess.run(
                [
                    ffmpeg_exe, "-v", "error", "-f", "lavfi",
                    "-i", "color=c=black:s=256x256:d=0.1",
                    *args, "-f", "null", "-",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if probe.returncode == 0:
                _CACHED_ENCODER = args
                return list(args)

        _CACHED_ENCODER = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"]
        return list(_CACHED_ENCODER)


def render(source, output, year, title=None, seconds=28, extra=(), say=print, workers=None):
    download(say)
    say("Reading timeline")
    ev = events(*load(source, year))
    geometry(ev)
    trips = [e for e in ev if e["trip"]]
    total = sum(e["km"] for e in ev)
    title = title or f"My Travel Timeline {year}"

    n = int(seconds * FPS)
    start, end = 15, n - 132
    weight = np.array([max(0.6, math.sqrt(e["km"] / 300)) if e["trip"] else 0 for e in ev])
    local = np.array([not e["trip"] for e in ev])
    weight[local] = (weight.sum() * 0.22 or 1) / max(local.sum(), 1)
    edge = start + np.r_[0, np.cumsum(weight)] / weight.sum() * (end - start)

    def state(f):
        i = int(np.clip(np.searchsorted(edge, f, "right") - 1, 0, len(ev) - 1))
        return i, float(np.clip((f - edge[i]) / (edge[i + 1] - edge[i]), 0, 1))

    final = view(np.concatenate([a for e in ev for a in e["xy"]]), 8)
    per_event = [view(np.concatenate(e["xy"]), 5.5 if e["trip"] else 4.2) for e in ev]
    target = np.array([final if f >= end else per_event[state(f)[0]] for f in range(n)])
    kernel = np.exp(-0.5 * (np.arange(-36, 37) / 13) ** 2)
    kernel /= kernel.sum()
    cam = np.stack([np.convolve(np.pad(target[:, j], 36, "edge"), kernel, "valid") for j in range(3)], 1)
    widths = np.exp(cam[:, 2])
    bounds = (
        max(-180, (cam[:, 0] - widths / 2).min()),
        max(-139, (cam[:, 1] - widths * H / W / 2).min()),
        min(180, (cam[:, 0] + widths / 2).max()),
        min(139, (cam[:, 1] + widths * H / W / 2).max()),
    )
    say("Building the map")
    base, R = basemap(*bounds)

    seen = [(p, edge[i] + (edge[i + 1] - edge[i]) * d) for i, e in enumerate(ev) for p, d in e["seen"]]
    coords, when = np.array([p for p, _ in seen]), np.array([f for _, f in seen])
    ends = [p for e in trips for p in (e["parts"][0][0], e["parts"][0][-1])]
    places = [
        (p["name"], p["latitude"], p["longitude"], p.get("pop_max") or 0)
        for p in (ft["properties"] for ft in json.loads((CACHE / "places.json").read_text("utf-8"))["features"])
    ]
    places += [(name, la, lo, 10**10) for name, la, lo in extra]
    labels = []
    for name, la, lo, pop in places:
        near = (abs(coords[:, 0] - la) < 0.14) & (abs(coords[:, 1] - lo) < 0.16)
        if near.any():
            if any(km_between((la, lo), p) < 20 for p in ends):
                pop += 10**9
            labels.append((pop, {"Jullundur": "Jalandhar"}.get(name, name), *units(la, lo), when[near].min()))
    labels.sort(key=lambda x: -x[0])

    f_km, f_date, f_title = font(104), font(40), font(60, True)
    f_label, f_plus, f_small = font(33), font(35), font(22)

    def text(draw, xy, s, f, anchor="mm", stroke=3):
        draw.text(xy, s, font=f, fill="white", anchor=anchor, stroke_width=stroke, stroke_fill=(20, 20, 20))

    def frame(f):
        cx, cy, logw = cam[f]
        w = math.exp(logw)
        s = W / w
        origin = np.array([cx - w / 2, cy - w * H / W / 2])
        shift = (np.array(bounds[:2]) - origin) * s
        M = np.float32([[s / R, 0, shift[0]], [0, s / R, shift[1]]])
        img = cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
        i, u = state(f)
        done, head, km = f >= end, None, 0
        for j, e in enumerate(ev[: i + 1]):
            part = 1 if j < i or done else u
            km += e["km"] * part
            reach = e["len"] * part
            for a, c in zip(e["xy"], e["cum"]):
                if c[0] > reach:
                    break
                k = np.searchsorted(c, reach, "right")
                q = a[:k]
                if k < len(a):
                    r = (reach - c[k - 1]) / max(c[k] - c[k - 1], 1e-9)
                    q = np.vstack([q, a[k - 1] + (a[k] - a[k - 1]) * r])
                q = (q - origin) * s + e["off"]
                p = (q * 8).astype(np.int32)
                cv2.polylines(img, [p], False, (15, 15, 20), 11 if e["trip"] else 7, cv2.LINE_AA, 3)
                cv2.polylines(img, [p], False, e["col"], 6 if e["trip"] else 4, cv2.LINE_AA, 3)
                if j == i:
                    head = q[-1]
        moving = head is not None and not done and f >= start
        if moving:
            at = (int(head[0]), int(head[1]))
            cv2.circle(img, at, 13, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, at, 8, ev[i]["col"], -1, cv2.LINE_AA)
        pic = Image.fromarray(img)
        draw = ImageDraw.Draw(pic)
        boxes = [(0, 0, W, 330), (0, H - 55, 620, H)]
        plus = None
        if moving and (ev[i]["trip"] or ev[i]["km"] >= 5):
            s_ = f"+{ev[i]['km'] * u:,.0f} km"
            tw = draw.textlength(s_, font=f_plus)
            px, py = min(head[0] + 22, W - tw - 12), head[1] + 48
            plus = ((px, py), s_)
            boxes.append((px - 6, py - 22, px + tw + 6, py + 22))
        for _, name, x, y, first in labels:
            X, Y = (x - origin[0]) * s, (y - origin[1]) * s
            if first > f or not (10 < X < W - 10 and 340 < Y < H - 60):
                continue
            tw = draw.textlength(name, font=f_label)
            for left in (False, True):
                bx = X - 14 - tw if left else X + 14
                b = (min(bx, X - 8), Y - 20, max(bx + tw, X + 8), Y + 20)
                if (
                    6 < bx
                    and bx + tw < W - 6
                    and not any(b[0] < o[2] and b[2] > o[0] and b[1] < o[3] and b[3] > o[1] for o in boxes)
                ):
                    boxes.append(b)
                    draw.ellipse((X - 7, Y - 7, X + 7, Y + 7), fill="white", outline=(20, 20, 20), width=2)
                    text(draw, (bx, Y), name, f_label, "lm")
                    break
        if plus:
            text(draw, plus[0], plus[1], f_plus, "lm")
        month = lambda e: datetime.fromisoformat(e["iso"]).strftime("%b")
        text(draw, (W / 2, 100), f"{total if done else km:,.0f} km", f_km, stroke=4)
        text(
            draw,
            (W / 2, 182),
            f"{len(trips)} trips · {month(ev[0])}–{month(ev[-1])} {year}" if done else f"{month(ev[i])} {year}",
            f_date,
            stroke=2,
        )
        text(draw, (W / 2, 252), title, f_title)
        text(draw, (24, H - 28), "Imagery: NASA Blue Marble / Natural Earth", f_small, "lm", 2)
        return np.asarray(pic)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    enc_args = _detect_encoder(ffmpeg_exe)
    cmd = [
        ffmpeg_exe, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *enc_args,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    max_workers = workers or min(8, max(2, (os.cpu_count() or 4)))
    done_frames = 0
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            pending = {}
            next_submit = 0
            next_write = 0
            while next_submit < min(n, max_workers * 2):
                pending[next_submit] = pool.submit(frame, next_submit)
                next_submit += 1

            while next_write < n:
                arr = pending.pop(next_write).result()
                proc.stdin.write(arr.tobytes())
                next_write += 1
                done_frames += 1
                if next_submit < n:
                    pending[next_submit] = pool.submit(frame, next_submit)
                    next_submit += 1
                if done_frames % 30 == 0:
                    say(f"Rendering {100 * done_frames // n}%")
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()

    if proc.wait():
        raise RuntimeError("ffmpeg failed")
    say(f"Done: {len(trips)} trips, {total:,.0f} km")
    return {"trips": len(trips), "total_km": round(total, 1)}


def parse_label(s):
    name, lat, lon = s.rsplit(",", 2)
    return name.strip(), float(lat), float(lon)
