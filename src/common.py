"""Shared tools: videos (list, start time, true frame rate), frame preprocessing, day / night,
excluded periods, safe csv writing."""
import datetime as dt
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import config as C

_TIME = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})(?:-(\d{1,3}))?")


# ---------------------------------------------------------------- videos

def start_time(path):
    """Recording start from the file name, e.g. '..._2026-11-25_06-45-09-483_Top.avi'."""
    m = _TIME.search(Path(path).name)
    if not m:
        return None
    y, mo, d, h, mi, s, ms = m.groups()
    return dt.datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), int((ms or "0").ljust(3, "0")) * 1000)


def parse_time(s):
    """'YYYY-MM-DD_HH-MM-SS' -> datetime (None if empty)."""
    s = (s or "").strip()
    return dt.datetime.strptime(s, "%Y-%m-%d_%H-%M-%S") if s else None


def list_videos(folder=None, pattern=None):
    """Videos of the folder, sorted by start time."""
    folder = Path(folder or C.DATA_DIR)
    vids = sorted(folder.glob(pattern or C.VIDEO_GLOB))
    if not vids:
        raise FileNotFoundError(f"No {pattern or C.VIDEO_GLOB} video in {folder}")
    bad = [v.name for v in vids if start_time(v) is None]
    if bad:
        raise ValueError("No readable time in the name of: " + ", ".join(bad))
    return sorted(vids, key=start_time)


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS), n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def true_fps(vids, tolerance=0.01):
    """The camera does not record exactly at the file's frame rate (~15.006 instead of 15 fps),
    which shifts computed times by several seconds at the end of a 12 h video. When a video is
    directly followed by another one, true fps = number of frames / gap between the two start
    times; other videos get the median relative correction.
    Returns (infos, fps): dicts keyed by video path."""
    infos = {v: video_info(v) for v in vids}
    fps, ratios = {}, []
    for v, nxt in zip(vids[:-1], vids[1:]):
        f, n = infos[v]["fps"], infos[v]["n_frames"]
        gap = (start_time(nxt) - start_time(v)).total_seconds()
        if f > 0 and n > 0 and abs(n / f - gap) / gap < tolerance:
            fps[v] = n / gap
            ratios.append(fps[v] / f)
    for v in vids:
        if v not in fps:
            fps[v] = infos[v]["fps"] * (float(np.median(ratios)) if ratios else 1.0)
    return infos, fps


def inventory(vids):
    """One row per video: start, end, duration, frame rates, gap (+) or overlap (-) with the next one."""
    infos, fps = true_fps(vids)
    rows = []
    for v in vids:
        t0 = start_time(v)
        dur = infos[v]["n_frames"] / fps[v]
        rows.append(dict(video=v.name, start=t0, end=t0 + dt.timedelta(seconds=dur), hours=dur / 3600,
                         n_frames=infos[v]["n_frames"], fps_file=infos[v]["fps"], fps_true=fps[v],
                         resolution=f"{infos[v]['width']}x{infos[v]['height']}"))
    t = pd.DataFrame(rows)
    t["gap_to_next_s"] = (t.start.shift(-1) - t.end).dt.total_seconds()
    return t


def frame_at(path, t_video, fps):
    """Frame (BGR) at t_video seconds from the start of the video (fps = true fps)."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(t_video * fps))))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


# ---------------------------------------------------------------- sequences

def split_times():
    """Times when the set-up moved (config.SPLITS)."""
    return {parse_time(s) for s in C.SPLITS}


def sequences(vids=None):
    """A sequence = one video, or a piece of video when the set-up moved (config.SPLITS): the LED ROI
    (step 1) and the animal ROIs (step 3) are drawn once per sequence.
    Returns [{name, video, start, end, fps}]; start / end = datetime of the split (None = start / end of
    the video); name = 'video_<start of the file>' (+ '_until_HHhMM' / '_from_HHhMM')."""
    vids = vids or list_videos()
    infos, fps = true_fps(vids)
    cuts = split_times()
    seqs = []
    for v in vids:
        t0 = start_time(v)
        t1 = t0 + dt.timedelta(seconds=infos[v]["n_frames"] / fps[v])
        cs = sorted(c for c in cuts if t0 < c < t1)
        base = "video_" + t0.strftime("%Y-%m-%d_%Hh%M")
        bounds = [None] + cs + [None]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if not cs:
                name = base
            elif a is None:
                name = f"{base}_until_{b:%Hh%M}"
            elif b is None:
                name = f"{base}_from_{a:%Hh%M}"
            else:
                name = f"{base}_{a:%Hh%M}-{b:%Hh%M}"
            seqs.append(dict(name=name, video=v, start=a, end=b, fps=fps[v]))
    return seqs


def sequence_of(seqs, video_name, t):
    for s in seqs:
        if s["video"].name == video_name and (s["start"] is None or s["start"] <= t) and \
                (s["end"] is None or t < s["end"]):
            return s
    return None



# ---------------------------------------------------------------- movement measure

def preprocess(grey):
    """Frame preparation of the pixel-change method (pixel_change.ipynb of CajalL2026_lulu):
    area downscaling (SCALE) then a small Gaussian blur (BLUR) against compression noise."""
    g = grey
    if C.SCALE != 1:
        g = cv2.resize(g, None, fx=C.SCALE, fy=C.SCALE, interpolation=cv2.INTER_AREA)
    if C.BLUR and C.BLUR > 1:
        g = cv2.GaussianBlur(g, (C.BLUR, C.BLUR), 0)
    return g


def changed_mask(img_t, img_before):
    """|delta - median(delta)| > DIFF_THRESHOLD, delta = img_t - img_before (2-D arrays of one ROI).
    Subtracting the median removes uniform brightness changes (e.g. the LED flash)."""
    delta = img_t.astype(np.float32) - img_before.astype(np.float32)
    d = np.abs(delta - np.median(delta))
    return d > C.DIFF_THRESHOLD, d


def step_name(p):
    return f"{int(round(p * 1000))}ms" if p < 1 else f"{p:g}s"


# ---------------------------------------------------------------- time, exclusions, files

def hours(s):
    """'HH:MM' -> hours (float)."""
    hh, mm = s.split(":")
    return int(hh) + int(mm) / 60


def phase(t):
    """'day' (room lights on, config.DAY) or 'night'."""
    h = t.hour + t.minute / 60
    return "day" if hours(C.DAY[0]) <= h < hours(C.DAY[1]) else "night"


def drop_excluded(df, roi_col="roi", time_col="onset_time"):
    """Removes the rows of the animal x time periods listed in config.EXCLUDE."""
    keep = pd.Series(True, index=df.index)
    t = pd.to_datetime(df[time_col])
    for e in C.EXCLUDE:
        a, b = parse_time(e.get("start")), parse_time(e.get("end"))
        m = df[roi_col] == e["roi"]
        if a:
            m &= t >= a
        if b:
            m &= t < b
        keep &= ~m
    return df[keep]


def save_csv(df, path, **kw):
    """Writes a csv; if the file is open in Excel (locked), says so instead of stopping."""
    try:
        df.to_csv(path, index=False, **kw)
        return True
    except PermissionError:
        print(f"WARNING: {Path(path).name} is open in another program (Excel?): not updated. Close it and run again.")
        return False


def roi_order(rois):
    """roi1, roi2, ..., roi10 in numeric order."""
    return sorted(set(rois), key=lambda s: (int(s[3:]) if s[3:].isdigit() else 0, s))
