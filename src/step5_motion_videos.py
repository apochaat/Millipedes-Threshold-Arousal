"""Step 5: one video per stimulus, -30 s .. +30 s, with the moving pixels highlighted in red.

The red pixels are exactly those counted in changed_px by step 4 (same settings in config.py):
  frames downscaled to 960x540 (SCALE) + 3x3 blur (BLUR), delta = I(t) - I(t - 2 s) (LAG),
  minus the median of delta inside each animal ROI, red where |delta - median| > DIFF_THRESHOLD.
So a pixel is red if it changed during the last 2 s (a movement stays red ~2 s).

On each video: ROI rectangles, time relative to the stimulus, changed_px of each ROI,
and a "STIMULUS" banner while the LED is on. Videos play in real time (video frame rate).

    python src/step5_motion_videos.py              # all stimuli kept by step 4
    python src/step5_motion_videos.py --stim 1 12  # only these stimulus numbers (column n of onsets.csv)

Outputs (config.DIR_VIDEOS): stim_XX_<date>_<time>.mp4
"""
import argparse
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

import config as C
from common import changed_mask, preprocess

DIR_VIDEOS = C.DIR_VIDEOS
RED_ALPHA = 0.65          # opacity of the red overlay
ROI_COLOURS = [(255, 200, 0), (0, 220, 0), (255, 0, 255), (0, 200, 255), (200, 200, 200)]


def text(img, s, org, scale=0.6, colour=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def make_video(args):
    path, fps, t_on, t_off, rois, n, onset_time, out_path = args
    n_lag = int(round(C.LAG * fps))
    f_on = int(round(t_on * fps))
    f_start = max(0, int(round((t_on - C.BEFORE) * fps)))
    f_end = int(round((t_on + C.AFTER) * fps))
    f_read = max(0, f_start - n_lag)
    rois_s = {k: tuple(int(round(v * C.SCALE)) for v in r) for k, r in rois.items()}

    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_read)
    W = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * C.SCALE))
    H = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * C.SCALE))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    buffer, f, written = {}, f_read, 0
    while f <= f_end:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        g = preprocess(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        buffer[f] = g
        buffer.pop(f - n_lag - 1, None)
        if f >= f_start:
            out = small.copy()
            before = buffer.get(f - n_lag)
            counts = {}
            if before is not None:
                mask = np.zeros(g.shape, bool)
                for k, (x, y, w, h) in rois_s.items():
                    m, _ = changed_mask(g[y:y + h, x:x + w], before[y:y + h, x:x + w])
                    mask[y:y + h, x:x + w] |= m
                    counts[k] = int(m.sum())
                out[mask] = (out[mask] * (1 - RED_ALPHA) + np.array([0, 0, 255]) * RED_ALPHA).astype(np.uint8)
            for i, (k, (x, y, w, h)) in enumerate(rois_s.items()):
                col = ROI_COLOURS[i % len(ROI_COLOURS)]
                cv2.rectangle(out, (x, y), (x + w, y + h), col, 1)
                lab = f"{k}: {counts[k]} px" if k in counts else k
                text(out, lab, (x + 4, y + 18), 0.5, col)
            t_rel = (f - f_on) / fps
            when = "before trigger" if t_rel < 0 else "after trigger"
            text(out, f"{t_rel:+.1f} seconds", (10, 40), 1.3, (255, 255, 255), 3)
            text(out, when, (12, 66), 0.6, (255, 255, 255), 1)
            text(out, f"stim {n} - {onset_time[:19]}", (10, H - 12), 0.55)
            if t_on <= f / fps <= max(t_off, t_on + 0.5):
                cv2.rectangle(out, (0, 0), (W - 1, H - 1), (0, 255, 255), 6)
                text(out, "STIMULUS", (W - 175, 40), 1.0, (0, 255, 255), 2)
            writer.write(out)
            written += 1
        f += 1
    cap.release()
    writer.release()
    return out_path.name, written


def jobs(stims=None):
    import step3_rois
    onsets = pd.read_csv(C.DIR_ONSETS / "onsets.csv")
    seqs = step3_rois.sequences()
    on = step3_rois.stimuli_with_sequence(onsets, seqs)
    if stims:
        on = on[on.n.isin(stims)]
    rois = step3_rois.load_rois()
    by_name = {s["name"]: s for s in seqs}
    DIR_VIDEOS.mkdir(parents=True, exist_ok=True)
    out = []
    for r in on.itertuples():
        if r.sequence not in rois:
            print(f"  stim {r.n}: no ROI for {r.sequence} -> skipped (run step 3)")
            continue
        s = by_name[r.sequence]
        t_off = r.t_video + float(r.duration_s)
        name = f"stim_{int(r.n):02d}_{pd.Timestamp(r.onset_time):%Y-%m-%d_%H-%M-%S}.mp4"
        out.append((s["video"], s["fps"], r.t_video, t_off, rois[r.sequence], int(r.n),
                    str(r.onset_time), DIR_VIDEOS / name))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stim", type=int, nargs="*", help="stimulus numbers (column n of onsets.csv)")
    ap.add_argument("--workers", type=int, default=C.WORKERS)
    a = ap.parse_args()
    js = jobs(a.stim)
    if not js:
        sys.exit("No stimulus to process.")
    print(f"Writing {len(js)} videos to {DIR_VIDEOS} ...", flush=True)
    with Pool(max(1, min(a.workers, len(js)))) as pool:
        for i, (name, nf) in enumerate(pool.imap_unordered(make_video, js), 1):
            print(f"  {i}/{len(js)}  {name}  ({nf} frames)", flush=True)


if __name__ == "__main__":
    main()
