"""Step 1: brightness of the stimulus LED, frame by frame, in absolute time.

Every video is read once from start to end (slow: ~1 h per 12 h video, several in parallel).
The result is saved; a video already done is not read again. Step 2 then finds the stimuli
on this curve without reading the videos again.

    python src/step1_led.py           # all videos of config.DATA_DIR
    python src/step1_led.py --redo    # read again even the videos already done

Outputs (config.DIR_LED): <video>.csv (one per video), led_all.csv
Columns: video, frame, video_time_s, abs_time, abs_time_s, grey
"""
import argparse
import datetime as dt
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

import config as C
from common import frame_at, list_videos, parse_time, start_time, true_fps


# ---------------------------------------------------------------- LED ROI

def led_roi(vids):
    """LED ROI and special periods: from config, otherwise drawn with the mouse."""
    if C.LED_ROI is not None:
        return list(C.LED_ROI), list(C.LED_PERIODS)
    _, fps = true_fps(vids[:2])
    frame = frame_at(vids[0], 60, fps[vids[0]])
    s = min(1.0, 1400 / frame.shape[1])
    small = cv2.resize(frame, None, fx=s, fy=s)
    print("Draw a rectangle around the LED, then press ENTER (and copy it to config.LED_ROI).")
    r = cv2.selectROI("LED - ENTER to confirm", small, showCrosshair=False)
    cv2.destroyAllWindows()
    roi = [int(round(v / s)) for v in r]
    print("LED_ROI =", roi)
    return roi, list(C.LED_PERIODS)


def video_segments(video, duration, roi, periods):
    """Pieces [t0, t1) (s from the start of the video) with the LED ROI of each piece."""
    t_start = start_time(video)
    cuts = {0.0, duration}
    for p in periods:
        for k in ("start", "end"):
            if p[k]:
                t = (parse_time(p[k]) - t_start).total_seconds()
                if 0 < t < duration:
                    cuts.add(t)
    cuts = sorted(cuts)
    segs = []
    for t0, t1 in zip(cuts[:-1], cuts[1:]):
        middle = t_start + dt.timedelta(seconds=(t0 + t1) / 2)
        r = roi
        for p in periods:
            if ((p["start"] is None or parse_time(p["start"]) <= middle) and
                    (p["end"] is None or middle < parse_time(p["end"]))):
                r = [int(v) for v in p["roi"]]
        segs.append((t0, t1, r))
    return segs


def all_segments(vids, roi, periods):
    infos, fps = true_fps(vids)
    return {v: video_segments(v, infos[v]["n_frames"] / fps[v], roi, periods) for v in vids}, fps


# ---------------------------------------------------------------- reading the videos

def csv_path(video):
    return C.DIR_LED / (video.stem + ".csv")


def process_video(args):
    """Reads one video and writes its CSV (first as .partial: a CSV only exists when complete)."""
    video, segs, fps, step = args
    bounds = [(int(round(t1 * fps)), r) for _, t1, r in segs]
    bounds[-1] = (10 ** 12, bounds[-1][1])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return f"ERROR: cannot open {video.name}"
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vals, frames, k, f = [], [], 0, 0
    while f < n:
        ok, frame = cap.read()
        if not ok:
            break
        while f >= bounds[k][0]:
            k += 1
        x, y, w, h = bounds[k][1]
        vals.append(float(cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).mean()))
        frames.append(f)
        for _ in range(step - 1):
            cap.grab()
        f += step
    cap.release()
    if not vals:
        return f"ERROR: no frame read in {video.name}"
    frames = np.array(frames)
    t_video = frames / fps
    t_abs = pd.Timestamp(start_time(video)) + pd.to_timedelta(np.round(t_video * 1000), unit="ms")
    d = pd.DataFrame(dict(video=video.name, frame=frames, video_time_s=np.round(t_video, 4),
                          abs_time=t_abs.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3], grey=np.round(vals, 3)))
    out = csv_path(video)
    d.to_csv(str(out) + ".partial", index=False)
    os.replace(str(out) + ".partial", out)
    return f"{video.name}: {len(frames)} frames read out of {n} ({len(frames) * step / fps / 3600:.2f} h)"


def run(vids=None, redo=False, workers=None):
    """Reads the videos not done yet, then merges everything. Returns the messages."""
    vids = vids or list_videos()
    C.DIR_LED.mkdir(parents=True, exist_ok=True)
    roi, periods = led_roi(vids)
    with open(C.DIR_LED / "led_roi.json", "w") as f:
        json.dump({"led": roi, "periods": periods}, f, indent=2)
    segs, fps = all_segments(vids, roi, periods)
    todo = [v for v in vids if redo or not csv_path(v).exists()]
    msgs = [f"already done: {v.name}" for v in vids if v not in todo]
    if todo:
        jobs = [(v, segs[v], fps[v], C.LED_STEP) for v in todo]
        nw = max(1, min(workers or C.WORKERS, len(jobs)))
        print(f"Reading {len(jobs)} video(s), {nw} in parallel (~1 h per 12 h video)...", flush=True)
        if nw == 1:
            msgs += [process_video(j) for j in jobs]
        else:
            with Pool(nw) as pool:
                for m in pool.imap_unordered(process_video, jobs):
                    print("  " + m, flush=True)
                    msgs.append(m)
    merge(vids)
    return msgs


def merge(vids=None):
    """All processed videos one after the other, abs_time_s counted from the start of the first one."""
    vids = vids or list_videos()
    done = [v for v in vids if csv_path(v).exists()]
    if not done:
        return None
    t_ref = start_time(done[0])
    parts = []
    for v in done:
        d = pd.read_csv(csv_path(v))
        d["abs_time_s"] = (start_time(v) - t_ref).total_seconds() + d.video_time_s
        parts.append(d)
    df = pd.concat(parts, ignore_index=True).sort_values("abs_time_s", kind="stable")
    df.to_csv(C.DIR_LED / "led_all.csv", index=False, float_format="%.4f")
    return df


def load():
    return pd.read_csv(C.DIR_LED / "led_all.csv")


# ---------------------------------------------------------------- quality control

def fig_led_roi(vids, n_max=12):
    """One thumbnail per video (or piece of video) with the LED ROI in red: it must frame the LED."""
    import matplotlib.pyplot as plt
    roi, periods = led_roi(vids)
    segs, fps = all_segments(vids, roi, periods)
    thumbs = []
    for v in vids:
        for t0, t1, (x, y, w, h) in segs[v]:
            frame = frame_at(v, min(t0 + 60, (t0 + t1) / 2), fps[v])
            if frame is None:
                continue
            x0, y0 = max(0, x - 120), max(0, y - 90)
            crop = frame[y0:y0 + 220, x0:x0 + 260, ::-1].copy()
            thumbs.append((crop, (x - x0, y - y0, w, h), f"{start_time(v) + dt.timedelta(seconds=t0):%d/%m %H:%M}"))
    thumbs = thumbs[:n_max]
    fig, axs = plt.subplots(1, len(thumbs), figsize=(2.4 * len(thumbs), 2.5), squeeze=False)
    for ax, (img, (x, y, w, h), title) in zip(axs[0], thumbs):
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="red", lw=1.5))
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle("LED ROI (red) at the start of each video / piece of video: it must frame the LED")
    fig.tight_layout()
    return fig


def check(df, vids=None):
    """Per video: frames read (% of the file), first / last time, brightness (min / median / max)."""
    vids = vids or list_videos()
    infos, _ = true_fps(vids)
    rows = []
    for v in vids:
        d = df[df.video == v.name]
        n = infos[v]["n_frames"]
        rows.append(dict(video=v.name[-30:], done=len(d) > 0, frames_read=len(d),
                         pct_read=round(100 * len(d) * C.LED_STEP / n, 1) if n else np.nan,
                         first=d.abs_time.iloc[0][5:19] if len(d) else "",
                         last=d.abs_time.iloc[-1][5:19] if len(d) else "",
                         grey_min=d.grey.min(), grey_median=d.grey.median(), grey_max=d.grey.max()))
    return pd.DataFrame(rows)


def fig_curve(df):
    """The whole curve: stimuli are the thin regular peaks (one per hour)."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(15, 3.6))
    for _, d in df.groupby("video", sort=False):
        ax.plot(pd.to_datetime(d.abs_time), d.grey, ",", alpha=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%Hh"))
    ax.set_ylabel("mean grey in LED ROI")
    ax.set_title(f"{df.video.nunique()} video(s), {len(df):,} frames (one colour per video)")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    for m in run(redo=a.redo, workers=a.workers):
        print(m)
