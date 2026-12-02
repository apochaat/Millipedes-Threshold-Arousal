"""Step 1: brightness of the stimulus LED, frame by frame, in absolute time.

The LED ROI is drawn by hand once per sequence (video, or piece of video when the set-up moved,
config.SPLITS): a rough area on the whole frame, then the LED itself on a zoom of that area.
Every video is then read once from start to end (several in parallel). The result is saved; a
video already done is not read again. Step 2 then finds the stimuli on this curve without reading
the videos again.

    python src/step1_led.py              # draws the missing LED ROIs, then reads the videos not done
    python src/step1_led.py --redraw     # draws every LED ROI again (then use --redo)
    python src/step1_led.py --redo       # reads again even the videos already done

Outputs (config.DIR_LED): led_rois.json {sequence: [x, y, w, h]}, <video>.csv (one per video), led_all.csv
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
from common import frame_at, list_videos, sequences, start_time, true_fps


# ---------------------------------------------------------------- LED ROI (drawn by hand)

LED_FILE = C.DIR_LED / "led_rois.json"


def load_led_rois():
    return json.loads(LED_FILE.read_text()) if LED_FILE.exists() else {}


def draw_led(frame, title):
    """Two clicks-and-drags: a rough area around the LED on the whole frame, then the exact LED on a
    x4 zoom of that area. ENTER to confirm each one. Returns [x, y, w, h] in video pixels."""
    s = min(1.0, 1400 / frame.shape[1])
    r = cv2.selectROI(f"{title} - 1/2: rough area around the LED, ENTER",
                      cv2.resize(frame, None, fx=s, fy=s), showCrosshair=False)
    cv2.destroyAllWindows()
    if r[2] == 0 or r[3] == 0:
        raise RuntimeError("No area drawn.")
    x0, y0, w0, h0 = [int(round(v / s)) for v in r]
    z = max(1, min(8, int(900 / max(w0, h0))))
    crop = cv2.resize(frame[y0:y0 + h0, x0:x0 + w0], None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    r = cv2.selectROI(f"{title} - 2/2: the LED only (zoom x{z}), ENTER", crop, showCrosshair=False)
    cv2.destroyAllWindows()
    if r[2] == 0 or r[3] == 0:
        raise RuntimeError("No LED drawn.")
    return [x0 + int(round(r[0] / z)), y0 + int(round(r[1] / z)), max(1, int(round(r[2] / z))),
            max(1, int(round(r[3] / z)))]


def draw_missing(vids=None, redraw=False):
    """Opens a window for every sequence (video, or piece of video, config.SPLITS) without LED ROI.
    The frame shown is taken 60 s after the start of the sequence. Saved in led_rois.json."""
    seqs = sequences(vids or list_videos())
    rois = {} if redraw else load_led_rois()
    C.DIR_LED.mkdir(parents=True, exist_ok=True)
    for q in seqs:
        if q["name"] in rois:
            continue
        t0 = (q["start"] - start_time(q["video"])).total_seconds() if q["start"] else 0.0
        print(f"{q['name']}: draw the LED (rough area, then the LED on the zoom).", flush=True)
        rois[q["name"]] = draw_led(frame_at(q["video"], t0 + 60, q["fps"]), q["name"])
        LED_FILE.write_text(json.dumps(rois, indent=2))
    return rois


def all_segments(vids):
    """Per video: pieces [t0, t1) (s from the start of the video) with their LED ROI, and the true fps."""
    rois = load_led_rois()
    infos, fps = true_fps(vids)
    segs = {v: [] for v in vids}
    for q in sequences(vids):
        if q["name"] not in rois:
            raise RuntimeError(f"No LED ROI for {q['name']}: run draw_missing() (python src/step1_led.py)")
        v = q["video"]
        t0 = (q["start"] - start_time(v)).total_seconds() if q["start"] else 0.0
        t1 = (q["end"] - start_time(v)).total_seconds() if q["end"] else infos[v]["n_frames"] / fps[v]
        segs[v].append((t0, t1, [int(x) for x in rois[q["name"]]]))
    return segs, fps


# ---------------------------------------------------------------- reading the videos

def csv_path(video):
    return C.DIR_LED / (video.stem + ".csv")


def luma_calibration(video, n_frames, positions=(0.1, 0.5, 0.9), tolerance=0.5):
    """Fast reading: converting every frame to colour (cap.read) takes ~90 % of the time of this step.
    With CAP_PROP_CONVERT_RGB = 0, OpenCV returns the raw decoded frame, whose first rows are the luma
    plane Y (grey levels, "limited range"). grey = a * Y + b gives the same values as
    cvtColor(BGR2GRAY) on the colour frame; a and b are fitted here on a few frames of this video.
    Returns (a, b), or None if the raw luma is not available or does not match (-> slow reading)."""
    col, raw = cv2.VideoCapture(str(video)), cv2.VideoCapture(str(video))
    raw.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    ys, gs = [], []
    try:
        for p in positions:
            for c in (col, raw):
                c.set(cv2.CAP_PROP_POS_FRAMES, int(p * n_frames))
            (ok1, fc), (ok2, fr) = col.read(), raw.read()
            if not (ok1 and ok2) or fr.ndim != 2 or fr.shape[0] < fc.shape[0] or fr.shape[1] != fc.shape[1]:
                return None
            gs.append(cv2.cvtColor(fc, cv2.COLOR_BGR2GRAY)[::8, ::8].ravel().astype(float))
            ys.append(fr[:fc.shape[0]][::8, ::8].ravel().astype(float))
    finally:
        col.release()
        raw.release()
    y, g = np.concatenate(ys), np.concatenate(gs)
    keep = (g > 2) & (g < 253)                           # avoid clipped pixels
    a, b = np.polyfit(y[keep], g[keep], 1)
    err = np.abs(g[keep] - (a * y[keep] + b))
    return (float(a), float(b)) if np.mean(err) < tolerance else None


def process_video(args):
    """Reads one video and writes its CSV (first as .partial: a CSV only exists when complete)."""
    video, segs, fps, step = args
    bounds = [(int(round(t1 * fps)), r) for _, t1, r in segs]
    bounds[-1] = (10 ** 12, bounds[-1][1])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return f"ERROR: cannot open {video.name}"
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cal = luma_calibration(video, n)
    if cal:
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    vals, frames, k, f = [], [], 0, 0
    while f < n:
        ok, frame = cap.read()
        if not ok:
            break
        while f >= bounds[k][0]:
            k += 1
        x, y, w, h = bounds[k][1]
        if cal:                                          # luma plane, mean then a * Y + b (linear)
            vals.append(cal[0] * float(frame[y:y + h, x:x + w].mean()) + cal[1])
        else:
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
    mode = f"fast luma reading, grey = {cal[0]:.4f} Y {cal[1]:+.2f}" if cal else "colour reading"
    return f"{video.name}: {len(frames)} frames read out of {n} ({len(frames) * step / fps / 3600:.2f} h, {mode})"


def run(vids=None, redo=False, workers=None):
    """Reads the videos not done yet, then merges everything. Returns the messages."""
    vids = vids or list_videos()
    C.DIR_LED.mkdir(parents=True, exist_ok=True)
    draw_missing(vids)
    segs, fps = all_segments(vids)
    todo = [v for v in vids if redo or not csv_path(v).exists()]
    msgs = [f"already done: {v.name}" for v in vids if v not in todo]
    if todo:
        jobs = [(v, segs[v], fps[v], C.LED_STEP) for v in todo]
        nw = max(1, min(workers or C.WORKERS, len(jobs)))
        print(f"Reading {len(jobs)} video(s), {nw} in parallel (~25 min per 12 h video for one process).", flush=True)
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
    segs, fps = all_segments(vids)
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
    p.add_argument("--redraw", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    a = p.parse_args()
    if a.redraw:
        draw_missing(redraw=True)
    for m in run(redo=a.redo, workers=a.workers):
        print(m)
