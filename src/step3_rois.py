"""Step 3: one rectangle (ROI) per animal, drawn once per "sequence".

A sequence = one video, split into pieces when the set-up moved (config.SPLITS), as in step 1.
You draw the ROIs on a frame taken 5 s before the first stimulus of the sequence.
ALWAYS DRAW THEM IN THE SAME ORDER: roi1 must be the same animal / box in every sequence
(check_order() tells you if that is not the case).

    python src/step3_rois.py            # draws the missing sequences
    python src/step3_rois.py --redraw   # draws all sequences again

Outputs (config.DIR_ROIS): rois.json  {sequence: {"roi1": [x, y, w, h], ...}}, rois.png
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd

import config as C
from common import frame_at, sequence_of, sequences, start_time

ROI_FILE = C.DIR_ROIS / "rois.json"


def stimuli_with_sequence(onsets, seqs):
    """Stimuli to measure (quality ok unless config.KEEP_DOUBTFUL), with their sequence and time in the video."""
    on = onsets if C.KEEP_DOUBTFUL else onsets[onsets.quality == "ok"]
    on = on.copy()
    on["t_abs"] = pd.to_datetime(on.onset_time)
    by_name = {s["video"].name: s["video"] for s in seqs}
    on["t_video"] = [(r.t_abs.to_pydatetime() - start_time(by_name[r.video])).total_seconds()
                     for r in on.itertuples()]
    on["sequence"] = [sequence_of(seqs, r.video, r.t_abs.to_pydatetime())["name"] for r in on.itertuples()]
    return on


def load_rois():
    return json.loads(ROI_FILE.read_text()) if ROI_FILE.exists() else {}


def reference_frame(seq, on):
    first = on[on.sequence == seq["name"]].t_video.min()
    return frame_at(seq["video"], max(0, first - 5), seq["fps"])


def draw(frame, title, guide=None):
    """guide: previous ROIs of this sequence, drawn as thin dashed-like grey boxes with their name,
    to keep the same order (they are only a guide: draw the new rectangles over them)."""
    s = min(1.0, 1400 / frame.shape[1])
    small = cv2.resize(frame, None, fx=s, fy=s) if s < 1 else frame.copy()
    for k, (x, y, w, h) in (guide or {}).items():
        p0, p1 = (int(x * s), int(y * s)), (int((x + w) * s), int((y + h) * s))
        cv2.rectangle(small, p0, p1, (160, 160, 160), 1)
        cv2.putText(small, f"old {k}", (p0[0] + 4, p0[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(small, f"old {k}", (p0[0] + 4, p0[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    boxes = cv2.selectROIs(title, small, showCrosshair=False)
    cv2.destroyAllWindows()
    return {f"roi{i}": [int(round(v / s)) for v in b] for i, b in enumerate(boxes, 1)}


def draw_missing(onsets, redraw=False):
    """Opens a window for every sequence (with stimuli) that has no ROI yet (all of them with redraw:
    the previous rois.json is first copied to rois_before_<date>.json and its ROIs shown as a guide)."""
    seqs = sequences()
    on = stimuli_with_sequence(onsets, seqs)
    seqs = [s for s in seqs if s["name"] in set(on.sequence)]
    old = load_rois()
    C.DIR_ROIS.mkdir(parents=True, exist_ok=True)
    if redraw and old:
        backup = C.DIR_ROIS / f"rois_before_{pd.Timestamp.now():%Y%m%d_%H%M}.json"
        backup.write_text(json.dumps(old, indent=2))
        print(f"Previous ROIs saved in {backup}")
    rois = {} if redraw else old
    for s in seqs:
        if s["name"] in rois:
            continue
        n = int((on.sequence == s["name"]).sum())
        print(f"{s['name']} ({n} stimuli): draw the ROIs, ENTER after each one, ESC to finish. "
              "Same order as before (old ROIs shown in grey)!", flush=True)
        r = draw(reference_frame(s, on), f"{s['name']} - ENTER after each ROI, ESC to finish", old.get(s["name"]))
        if not r:
            raise RuntimeError("No ROI drawn.")
        rois[s["name"]] = r
        ROI_FILE.write_text(json.dumps(rois, indent=2))
    return rois, seqs, on


# ---------------------------------------------------------------- quality control

def fig_rois(onsets, ncol=3):
    """Reference frame of every sequence with its ROIs: each rectangle must contain one whole box."""
    import matplotlib.pyplot as plt
    seqs = sequences()
    on = stimuli_with_sequence(onsets, seqs)
    rois = load_rois()
    seqs = [s for s in seqs if s["name"] in rois]
    nrow = int(np.ceil(len(seqs) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 3.3 * nrow), squeeze=False)
    colours = plt.cm.tab10.colors
    for ax, s in zip(axs.flat, seqs):
        frame = reference_frame(s, on)
        ax.imshow(frame[:, :, ::-1])
        for i, (k, (x, y, w, h)) in enumerate(rois[s["name"]].items()):
            ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=colours[i % 10], lw=1.5))
            ax.text(x + 8, y + 40, k, color=colours[i % 10], fontsize=9, weight="bold")
        ax.set_title(s["name"], fontsize=8)
        ax.axis("off")
    for ax in list(axs.flat)[len(seqs):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def check_order(rois=None):
    """Centre of each ROI in each sequence and its distance to the median centre of that ROI.
    A distance close to the ROI size means two ROIs were swapped (drawn in another order)."""
    rois = rois or load_rois()
    rows = []
    for seq, rr in rois.items():
        for k, (x, y, w, h) in rr.items():
            rows.append(dict(sequence=seq, roi=k, cx=x + w / 2, cy=y + h / 2, w=w, h=h))
    t = pd.DataFrame(rows)
    med = t.groupby("roi")[["cx", "cy", "w", "h"]].transform("median")
    t["shift_px"] = np.hypot(t.cx - med.cx, t.cy - med.cy).round(0)
    t["ok"] = t.shift_px < 0.4 * np.minimum(med.w, med.h)
    n_per_seq = t.groupby("sequence").roi.count()
    return t, n_per_seq


if __name__ == "__main__":
    import step2_onsets
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--redraw", action="store_true")
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    onsets = step2_onsets.load()
    draw_missing(onsets, redraw=a.redraw)
    fig_rois(onsets).savefig(C.DIR_ROIS / "rois.png", dpi=90)
    t, _ = check_order()
    print(t.to_string(index=False))
