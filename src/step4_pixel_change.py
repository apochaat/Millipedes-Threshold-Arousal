"""Step 4: pixel change in each animal ROI, from -30 s to +30 s around every stimulus.

Method of pixel_change.ipynb (github.com/Nomnomnoma/CajalL2026_lulu):
  frames downscaled to 960x540 (SCALE) + 3x3 Gaussian blur (BLUR), then inside the ROI
  delta = I(t) - I(t - 2 s) (LAG) minus the median of delta (removes a uniform brightness
  change, e.g. the LED flash; the animal does not move the median, the floor fills most of the ROI):
    changed_px       number of pixels with |delta - median| > 12 grey levels (DIFF_THRESHOLD)
    mean_diff        mean |delta - median| (no threshold)
    frac_changed_px  changed_px / number of ROI pixels (comparable between ROIs of different size)
A still animal gives changed_px = 0. The 2 s lag lets slow movements add up while noise does not.
STEPS only sets how often a measurement is taken; a value at t covers t - 2 s .. t, so a movement
starting at the stimulus shows from 0 to ~2.5 s. The frame used at t is the real video frame
closest to t (no interpolation).

    python src/step4_pixel_change.py
    python src/step4_pixel_change.py --figures   # only redraws the curves from samples_<step>.csv

Outputs (config.DIR_PIXELS): samples_<step>.csv (one row per stimulus x ROI x time),
                             means_<step>.csv, curves_changed_px_<step>.png
"""
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

import config as C
from common import changed_mask, preprocess, roi_order, step_name


def bounding_box(rois):
    """Box around all ROIs (even bounds so that downscaling falls on whole pixels) and the ROIs
    in the downscaled box."""
    X0 = min(r[0] for r in rois.values()) // 2 * 2
    Y0 = min(r[1] for r in rois.values()) // 2 * 2
    X1 = max(r[0] + r[2] for r in rois.values())
    Y1 = max(r[1] + r[3] for r in rois.values())
    X1, Y1 = X1 + X1 % 2, Y1 + Y1 % 2
    local = {k: tuple(int(round(v * C.SCALE)) for v in (x - X0, y - Y0, w, h)) for k, (x, y, w, h) in rois.items()}
    return (X0, Y0, X1, Y1), local


def process_stimulus(args):
    """Reads [onset - BEFORE - LAG, onset + AFTER] once and returns all measurements."""
    path, fps, t_on, rois, info = args
    samples = {}                                           # frame -> [(step, t_rel)]
    for p in C.STEPS:
        for k in range(-int(np.ceil(C.BEFORE / p - 1e-9)), int(np.ceil(C.AFTER / p - 1e-9)) + 1):
            samples.setdefault(int(np.rint((t_on + k * p) * fps)), []).append((p, round(k * p, 4)))
    n_lag = int(round(C.LAG * fps))
    f0, f1 = max(0, min(samples) - n_lag), max(samples)
    (X0, Y0, X1, Y1), local = bounding_box(rois)

    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    buffer, rows, f = {}, [], f0
    while f <= f1:
        ok, frame = cap.read()
        if not ok:
            break
        buffer[f] = preprocess(cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY))
        buffer.pop(f - n_lag - 1, None)                    # keep only the last LAG seconds
        before = buffer.get(f - n_lag)
        if f in samples and before is not None:
            for k, (x, y, w, h) in local.items():
                m, d = changed_mask(buffer[f][y:y + h, x:x + w], before[y:y + h, x:x + w])
                npx = int(np.count_nonzero(m))
                for p, t_rel in samples[f]:
                    rows.append(dict(info, step_s=p, roi=k, t_rel_s=t_rel, frame=int(f), changed_px=npx,
                                     mean_diff=round(float(d.mean()), 4), frac_changed_px=round(npx / m.size, 5)))
        f += 1
    cap.release()
    return rows


def run(onsets, workers=None):
    """Measures around every stimulus to keep (needs the ROIs of step 3). Returns {step: samples}."""
    import matplotlib.pyplot as plt
    import step3_rois
    seqs = step3_rois.sequences()
    on = step3_rois.stimuli_with_sequence(onsets, seqs)
    rois = step3_rois.load_rois()
    missing = sorted(set(on.sequence) - set(rois))
    if missing:
        raise RuntimeError("No ROI for: " + ", ".join(missing) + " -> run step 3 first")
    by_name = {s["name"]: s for s in seqs}
    jobs = [(by_name[r.sequence]["video"], by_name[r.sequence]["fps"], r.t_video, rois[r.sequence],
             dict(sequence=r.sequence, video=r.video, stimulus=int(r.n), onset_time=r.onset_time))
            for r in on.itertuples()]
    print(f"Measuring around {len(jobs)} stimuli (steps: {', '.join(step_name(p) for p in C.STEPS)})...", flush=True)
    rows = []
    with Pool(max(1, min(workers or C.WORKERS, len(jobs)))) as pool:
        for i, res in enumerate(pool.imap(process_stimulus, jobs), 1):
            rows += res
            print(f"\r  {i}/{len(jobs)} stimuli", end="", flush=True)
    print()
    df = pd.DataFrame(rows)
    C.DIR_PIXELS.mkdir(parents=True, exist_ok=True)
    out = {}
    for p in C.STEPS:
        d = df[df.step_s == p].drop(columns="step_s").sort_values(["stimulus", "roi", "t_rel_s"])
        d.to_csv(C.DIR_PIXELS / f"samples_{step_name(p)}.csv", index=False)
        means(d).to_csv(C.DIR_PIXELS / f"means_{step_name(p)}.csv", index=False, float_format="%.5f")
        fig = fig_mean_curves(d)
        fig.savefig(C.DIR_PIXELS / f"curves_changed_px_{step_name(p)}.png", dpi=110)
        plt.close(fig)
        out[p] = d
    return out


def means(d):
    g = d.groupby(["roi", "t_rel_s"])[["changed_px", "mean_diff", "frac_changed_px"]]
    m = g.mean().add_suffix("_mean").join(g.sem().add_suffix("_sem"))
    m.insert(0, "n", g.size())
    return m.reset_index()


def load(step=None):
    return pd.read_csv(C.DIR_PIXELS / f"samples_{step_name(step or C.ANALYSIS_STEP)}.csv")


# ---------------------------------------------------------------- quality control

def fig_example(onsets, stimulus=None, roi="roi1", t_rel=1.0):
    """What one sample measures: frames t - LAG and t, |delta - median|, and the pixels counted
    in changed_px (red). By default, the stimulus where this ROI changes most just after onset."""
    import matplotlib.pyplot as plt
    import step3_rois
    seqs = step3_rois.sequences()
    on = step3_rois.stimuli_with_sequence(onsets, seqs)
    if stimulus is None:
        d = load()
        d = d[(d.roi == roi) & d.t_rel_s.between(0, 5)]
        stimulus = int(d.loc[d.changed_px.idxmax(), "stimulus"])
    r = on[on.n == stimulus].iloc[0]
    s = {q["name"]: q for q in seqs}[r.sequence]
    x, y, w, h = step3_rois.load_rois()[r.sequence][roi]
    t = r.t_video + t_rel
    imgs = []
    for tt in (t - C.LAG, t):
        cap = cv2.VideoCapture(str(s["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(tt * s["fps"])))
        ok, frame = cap.read()
        cap.release()
        x0, y0 = x // 2 * 2, y // 2 * 2
        imgs.append(preprocess(cv2.cvtColor(frame[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2GRAY)))
    m, d = changed_mask(imgs[1], imgs[0])
    over = cv2.cvtColor(imgs[1], cv2.COLOR_GRAY2RGB)
    over[m] = (255, 40, 40)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
    ax[0].imshow(imgs[0], cmap="gray", vmin=0, vmax=255)
    ax[0].set_title(f"t - {C.LAG:g} s")
    ax[1].imshow(imgs[1], cmap="gray", vmin=0, vmax=255)
    ax[1].set_title(f"t = stimulus {stimulus} {'+' if t_rel >= 0 else ''}{t_rel:g} s")
    im = ax[2].imshow(d, cmap="magma", vmin=0, vmax=40)
    ax[2].set_title(f"|delta - median|, mean_diff = {d.mean():.2f}")
    ax[3].imshow(over)
    ax[3].set_title(f"changed_px = {int(m.sum())} (red)")
    for a in ax:
        a.axis("off")
    plt.colorbar(im, ax=ax[2], shrink=0.7)
    fig.suptitle(f"{roi}, {r.onset_time}", fontsize=9)
    fig.tight_layout()
    return fig


def noise_check(d):
    """Per ROI: share of samples with changed_px exactly 0 (animal still, noise fully removed),
    median and 99th percentile; and the LED artefact test: mean changed_px just after the
    onset (0..2 s) vs before (-10..-2 s). They should be close (the flash is not movement)."""
    rows = []
    for r in roi_order(d.roi):
        x = d[d.roi == r]
        rows.append(dict(roi=r, pct_zero=round(100 * (x.changed_px == 0).mean(), 1),
                         median=x.changed_px.median(), p99=x.changed_px.quantile(0.99),
                         mean_before=round(x[x.t_rel_s.between(-10, -2)].changed_px.mean(), 1),
                         mean_0_2s=round(x[x.t_rel_s.between(0.01, 2)].changed_px.mean(), 1)))
    return pd.DataFrame(rows)


def fig_mean_curves(d, measure="changed_px", window=None, yscale=None, ymax=None):
    """Every stimulus (grey) and the mean +- SEM (black), per ROI.

    window  (t0, t1) in s, the part shown (default config.CURVE_WINDOW); (-30, 30) = everything.
    yscale  "symlog" (default config.CURVE_YSCALE): linear from 0 to MOVE_THRESHOLD, logarithmic above,
            so a still animal (0), a small movement (~100) and a large one (~10 000) are all readable;
            "linear": plain scale, cut at ymax (default: 99th percentile of the window, per ROI).
    The dotted line is MOVE_THRESHOLD (the animal moves above it)."""
    import matplotlib.pyplot as plt
    window = window or C.CURVE_WINDOW
    yscale = yscale or C.CURVE_YSCALE
    d = d[d.t_rel_s.between(*window)]
    rois = roi_order(d.roi)
    fig, axs = plt.subplots(len(rois), 1, figsize=(11, 2.6 * len(rois)), sharex=True, squeeze=False)
    for ax, r in zip(axs[:, 0], rois):
        x = d[d.roi == r]
        for _, dd in x.groupby("stimulus"):
            ax.plot(dd.t_rel_s, dd[measure], c="0.7", lw=0.6, alpha=0.7)
        g = x.groupby("t_rel_s")[measure]
        m, e = g.mean(), g.sem()
        ax.fill_between(m.index, m - e, m + e, color="k", alpha=0.25, lw=0)
        ax.plot(m.index, m, c="k", lw=1.6)
        ax.axvline(0, c="r", ls="--", lw=0.8)
        if measure == "changed_px":
            ax.axhline(C.MOVE_THRESHOLD, c="#2a6fdb", ls=":", lw=1)
        if yscale == "symlog":
            ax.set_yscale("symlog", linthresh=C.MOVE_THRESHOLD, linscale=1)
            ax.set_ylim(0, max(10 * C.MOVE_THRESHOLD, 1.3 * x[measure].max()))
        else:
            top = ymax or x[measure].quantile(0.99)
            ax.set_ylim(0, top)
            n_cut = int(x.groupby("stimulus")[measure].max().gt(top).sum())
            if n_cut:
                ax.text(0.995, 0.97, f"{n_cut} curves go above the top", transform=ax.transAxes, ha="right",
                        va="top", fontsize=7, color="0.4")
        ax.set_ylabel(f"{r}\n{measure}", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[-1, 0].set_xlim(*window)
    axs[-1, 0].set_xlabel("time from stimulus onset (s)")
    scale = (f"linear up to {C.MOVE_THRESHOLD} (dotted line = movement threshold), logarithmic above"
             if yscale == "symlog" else "linear scale")
    fig.suptitle(f"{measure}: {d.stimulus.nunique()} stimuli (grey), mean +- SEM (black), "
                 f"{window[0]:g} to {window[1]:g} s; {scale}", fontsize=10)
    fig.tight_layout()
    return fig


def curves(**kw):
    """Redraws curves_changed_px_<step>.png from the saved samples (no video read)."""
    import matplotlib.pyplot as plt
    for p in C.STEPS:
        fig = fig_mean_curves(load(p), **kw)
        fig.savefig(C.DIR_PIXELS / f"curves_changed_px_{step_name(p)}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--figures" in sys.argv:                  # only redraws the curves, no video read
        import matplotlib
        matplotlib.use("Agg")
        curves()
    else:
        import step2_onsets
        run(step2_onsets.load())
        print(noise_check(load()).to_string(index=False))
