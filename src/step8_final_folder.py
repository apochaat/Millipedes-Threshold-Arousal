"""Step 8: one clean folder with every step of the analysis and the final results.

Nothing is measured again: it reads the outputs of steps 1-7 and adds the per-stimulus figures.

  01_raw_videos/        inventory of the videos (not copied) + one frame of each
  02_rois/              animal ROIs (json) + one image per sequence, LED ROI, segmentation checks
  03_led_timing/        stimuli.csv (LED onset / offset of every kept stimulus), rejected flashes, overview
  04_led_per_stimulus/  LED brightness -10..+10 s around every stimulus (one figure each, gallery, csv)
  05_pixel_change/      changed_px every 2 s, -30..+30 s: one figure per stimulus (all animals),
                        one grid per animal, mean curve, data
  06_before_after/      mean changed_px before / after every stimulus, per animal, day / night
  07_stimulus_videos/   the step-5 clips (-30..+30 s, moving pixels in red; stimulus at 0:30)
  08_automatic_scoring/ responses (step 6) and states (step 7), with their statistics
  09_manual_scoring/    Excel sheet to score every animal x stimulus by hand (never overwritten)
  README.md             what is where, method, main results

    python src/step8_final_folder.py               # -> config.DIR_FINAL
    python src/step8_final_folder.py --no-videos   # do not copy the clips
"""
import argparse
import datetime as dt
import math
import re
import shutil
import sys

import cv2
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import step1_led
import step2_onsets
import step3_rois
from common import drop_excluded, frame_at, inventory, list_videos, phase, roi_order, save_csv, step_name

FINAL = C.DIR_FINAL
DIRS = {k: FINAL / v for k, v in dict(
    raw="01_raw_videos", rois="02_rois", timing="03_led_timing", led="04_led_per_stimulus",
    px="05_pixel_change", ba="06_before_after", clips="07_stimulus_videos", auto="08_automatic_scoring",
    manual="09_manual_scoring").items()}
LED_WIN = (-10, 10)             # s, LED window around each stimulus
BLUE, ORANGE, RED, INK, GREY = "#2a6fdb", "#e07b28", "#d62728", "#333333", "#999999"
ROI_BGR = [(219, 111, 42), (40, 123, 224), (40, 160, 44), (189, 103, 148), (127, 127, 127)]


def log(s):
    print(s, flush=True)


def stim_name(r):
    return f"stim_{int(r.n):03d}_{pd.to_datetime(r.onset_time):%Y-%m-%d_%Hh%M}"


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, path, dpi=110):
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------- inputs

def load_stimuli(vids):
    """Kept stimuli with sequence, time in the video, day / night and name of their clip."""
    onsets = step2_onsets.load()
    stim = step3_rois.stimuli_with_sequence(onsets, step3_rois.sequences(vids)).reset_index(drop=True)
    stim["t_video_s"] = stim.t_video
    stim["phase"] = [phase(t) for t in pd.to_datetime(stim.onset_time)]
    by_n = {int(re.match(r"stim_(\d+)_", f.name).group(1)): f.name for f in C.DIR_VIDEOS.glob("stim_*.mp4")}
    stim["clip"] = [by_n.get(int(n), "") for n in stim.n]
    return onsets, stim


def load_tables():
    """Pixel change (FIGURE_STEP), states (step 7), responses (step 6), without config.EXCLUDE."""
    px = drop_excluded(pd.read_csv(C.DIR_PIXELS / f"samples_{step_name(C.FIGURE_STEP)}.csv"))
    states = drop_excluded(pd.read_csv(C.DIR_STATES / "states.csv"), "animal")
    cls = drop_excluded(pd.read_csv(C.DIR_RESPONSES / "classification.csv"))
    return px, states, cls


# ---------------------------------------------------------------- 01 raw videos

def raw_videos(vids, stim):
    d = DIRS["raw"]
    inv = inventory(vids)
    inv["n_stimuli_kept"] = [int((stim.video == v).sum()) for v in inv.video]
    inv["folder"] = str(C.DATA_DIR)
    save_csv(inv, d / "videos.csv", float_format="%.4f")
    ncol = int(math.ceil(len(vids) / 2))
    fig, axs = plt.subplots(2, ncol, figsize=(3.2 * ncol, 4.4), squeeze=False)
    for ax, v, r in zip(axs.flat, vids, inv.itertuples()):
        f = frame_at(v, 600, r.fps_true)
        if f is not None:
            ax.imshow(f[::4, ::4, ::-1])
        ax.set_title(f"{r.start:%d/%m %H:%M} ({r.hours:.1f} h, {r.n_stimuli_kept} stim.)", fontsize=8)
        ax.axis("off")
    for ax in list(axs.flat)[len(vids):]:
        ax.axis("off")
    fig.suptitle("Raw videos: one frame 10 min after the start of each file")
    fig.tight_layout()
    save(fig, d / "videos_preview.png")
    return inv


# ---------------------------------------------------------------- 02 ROIs

def rois_images(onsets, vids):
    d = DIRS["rois"]
    shutil.copy2(step3_rois.ROI_FILE, d / "rois.json")
    seqs = step3_rois.sequences(vids)
    on = step3_rois.stimuli_with_sequence(onsets, seqs)
    rois = step3_rois.load_rois()
    for s in seqs:
        if s["name"] not in rois:
            continue
        frame = step3_rois.reference_frame(s, on)
        if frame is None:
            continue
        for i, (k, (x, y, w, h)) in enumerate(rois[s["name"]].items()):
            c = ROI_BGR[i % len(ROI_BGR)]
            cv2.rectangle(frame, (x, y), (x + w, y + h), c, 4)
            cv2.putText(frame, k, (x + 12, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.putText(frame, k, (x + 12, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, c, 3, cv2.LINE_AA)
        n = int((on.sequence == s["name"]).sum())
        cv2.putText(frame, f"{s['name']}  ({n} stimuli)", (20, frame.shape[0] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.imwrite(str(d / f"rois_{s['name']}.jpg"), cv2.resize(frame, None, fx=0.5, fy=0.5),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    save(step3_rois.fig_rois(onsets), d / "rois_all_sequences.png", dpi=90)
    save(step1_led.fig_led_roi(vids), d / "led_roi.png")
    for f in sorted(C.DIR_STATES.glob("check_*.jpg")):
        shutil.copy2(f, d / f.name.replace("check_", "segmentation_"))


# ---------------------------------------------------------------- 03 + 04 LED

def load_led():
    led = pd.read_csv(C.DIR_LED / "led_all.csv", usecols=["video", "abs_time", "abs_time_s", "grey"])
    return led.sort_values("abs_time_s", kind="stable").reset_index(drop=True)


def led_timing(onsets, stim, led):
    d = DIRS["timing"]
    cols = ["n", "onset_time", "offset_time", "duration_s", "phase", "sequence", "video", "onset_frame",
            "t_video_s", "amplitude", "snr", "clip"]
    save_csv(stim[cols], d / "stimuli.csv", float_format="%.3f")
    rej = onsets[onsets.quality != "ok"]
    save_csv(rej[["n", "onset_time", "duration_s", "amplitude", "snr", "video", "reason"]],
             d / "rejected_flashes.csv", float_format="%.3f")
    fps = 1 / float(np.median(np.diff(led.abs_time_s.to_numpy()[:1000])))
    curve = led.assign(baseline=led.groupby("video").grey.transform(
        lambda g: g.rolling(int(60 * fps), center=True, min_periods=1).median()))
    save(step2_onsets.fig_overview(curve, onsets), d / "led_overview.png")
    save(step2_onsets.fig_distributions(onsets), d / "led_durations_intervals.png")


def led_per_stimulus(stim, led):
    d = DIRS["led"]
    (d / "per_stimulus").mkdir(exist_ok=True)
    ts, g = led.abs_time_s.to_numpy(), led.grey.to_numpy()
    rows, traces = [], []
    for r in stim.itertuples():
        i0, i1 = np.searchsorted(ts, [r.onset_s + LED_WIN[0], r.onset_s + LED_WIN[1]])
        t, y = ts[i0:i1] - r.onset_s, g[i0:i1]
        traces.append((r, t, y))
        before, after = y[t < 0].mean(), y[t > r.duration_s].mean()
        rows.append(dict(n=r.n, onset_time=r.onset_time, offset_time=r.offset_time, duration_s=r.duration_s,
                         grey_before=before, grey_during=y[(t >= 0) & (t <= r.duration_s)].mean(), grey_after=after))
        on = pd.to_datetime(r.onset_time)
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.axvspan(LED_WIN[0], 0, color=BLUE, alpha=0.07, lw=0)
        ax.axvspan(r.duration_s, LED_WIN[1], color=ORANGE, alpha=0.07, lw=0)
        ax.axvspan(0, r.duration_s, color=RED, alpha=0.25, lw=0)
        ax.plot(t, y, ".-", ms=2.5, lw=0.7, color=INK)
        ax.hlines(before, LED_WIN[0], 0, color=BLUE, lw=2, label=f"before {before:.1f}")
        ax.hlines(after, r.duration_s, LED_WIN[1], color=ORANGE, lw=2, label=f"after {after:.1f}")
        ax.set_xlim(*LED_WIN)
        ax.set_xlabel("time from LED onset (s)")
        ax.set_ylabel("LED grey level")
        ax.set_title(f"stimulus {r.n} ({r.phase}): ON {on:%d/%m/%Y %H:%M:%S.%f}"[:-3] +
                     f"  OFF {pd.to_datetime(r.offset_time):%H:%M:%S.%f}"[:-3] + f"  ({r.duration_s:.2f} s)",
                     fontsize=9)
        sec = ax.secondary_xaxis("top")
        ticks = np.arange(LED_WIN[0], LED_WIN[1] + 1, 5)
        sec.set_xticks(ticks)
        sec.set_xticklabels([(on + pd.Timedelta(seconds=float(k))).strftime("%H:%M:%S") for k in ticks], fontsize=7)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        clean(ax)
        fig.tight_layout()
        save(fig, d / "per_stimulus" / f"{stim_name(r)}_led.png", dpi=100)
    save_csv(pd.DataFrame(rows), d / "led_before_during_after.csv", float_format="%.3f")
    save_csv(pd.concat([pd.DataFrame(dict(n=r.n, onset_time=r.onset_time, t_rel_s=t, grey=y)) for r, t, y in traces]),
             d / "led_traces_-10_+10s.csv", float_format="%.4f")
    ncol = 10
    nrow = int(math.ceil(len(traces) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(1.9 * ncol, 1.6 * nrow), squeeze=False, sharex=True)
    for ax, (r, t, y) in zip(axs.flat, traces):
        k = (t > -3) & (t < 3)
        ax.axvspan(0, r.duration_s, color=RED, alpha=0.25, lw=0)
        ax.plot(t[k], y[k], ".-", ms=1.5, lw=0.6, color=INK)
        ax.set_title(f"{r.n}  {pd.to_datetime(r.onset_time):%d/%m %H:%M:%S}", fontsize=6.5)
        ax.tick_params(labelsize=5)
    for ax in list(axs.flat)[len(traces):]:
        ax.axis("off")
    fig.suptitle("LED around every kept stimulus (-3..+3 s from onset, red = LED on)", fontsize=10)
    fig.tight_layout()
    save(fig, d / "led_gallery_all_stimuli.png")


# ---------------------------------------------------------------- 05 + 06 pixel change

def mean_before_after(x, duration):
    return x.loc[x.t_rel_s < 0, "changed_px"].mean(), x.loc[x.t_rel_s > duration, "changed_px"].mean()


def fig_animal(px, stim, roi):
    """One small plot per stimulus for one animal: red = stimulus, blue / orange = mean before / after."""
    dur = dict(zip(stim.n, stim.duration_s))
    x_roi = px[px.roi == roi]
    stims = sorted(x_roi.stimulus.unique())
    ncol = 6 if len(stims) > 12 else min(len(stims), 4)
    nrow = math.ceil(len(stims) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.2 * nrow + 0.6), sharex=True, squeeze=False)
    for i, n in enumerate(stims):
        ax = axs[i // ncol][i % ncol]
        x = x_roi[x_roi.stimulus == n].sort_values("t_rel_s")
        du = dur.get(n, 0.5)
        b, a = mean_before_after(x, du)
        ax.axvspan(-30, 0, color=BLUE, alpha=0.07, lw=0)
        ax.axvspan(du, 30, color=ORANGE, alpha=0.07, lw=0)
        ax.axvspan(0, du, color=RED, alpha=0.35, lw=0)
        ax.plot(x.t_rel_s, x.changed_px, color=INK, lw=1)
        ax.hlines(b, -30, 0, color=BLUE, lw=2)
        ax.hlines(a, du, 30, color=ORANGE, lw=2)
        ax.set_title(f"{n}: {pd.to_datetime(x.onset_time.iloc[0]):%d/%m %H:%M}", fontsize=9)
        ax.text(0.02, 0.96, f"before {b:.0f}\nafter {a:.0f}\nΔ {a - b:+.0f}", transform=ax.transAxes,
                fontsize=7, va="top", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
        ax.tick_params(labelsize=7)
        clean(ax)
    for j in range(len(stims), nrow * ncol):
        axs[j // ncol][j % ncol].axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("time from stimulus (s)", fontsize=8)
    fig.suptitle(f"{roi}: changed_px around each stimulus ({len(stims)} stimuli)\n"
                 "red = stimulus; blue = before (mean); orange = after (mean)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / fig.get_figheight()))
    return fig


def pixel_figures(stim, px, states):
    d = DIRS["px"]
    (d / "per_stimulus").mkdir(exist_ok=True)
    (d / "per_animal").mkdir(exist_ok=True)
    rois = roi_order(px.roi)
    keep = ["stimulus", "onset_time", "sequence", "roi", "t_rel_s", "frame", "changed_px", "mean_diff"]
    save_csv(px[keep], d / f"changed_px_{step_name(C.FIGURE_STEP)}.csv", float_format="%.3f")
    st = states.set_index(["stimulus", "animal"])
    ymax = max(400, float(px.changed_px.quantile(0.995)))
    for r in stim.itertuples():
        x_s = px[px.stimulus == r.n]
        fig, axs = plt.subplots(len(rois), 1, figsize=(8, 1.9 * len(rois) + 0.7), sharex=True, squeeze=False)
        for ax, roi in zip(axs[:, 0], rois):
            clean(ax)
            ax.set_ylabel(roi)
            x = x_s[x_s.roi == roi].sort_values("t_rel_s")
            if x.empty:
                ax.text(0.5, 0.5, f"{roi}: excluded (config.EXCLUDE)", transform=ax.transAxes, ha="center", color=GREY)
                continue
            b, a = mean_before_after(x, r.duration_s)
            ax.axvspan(-30, 0, color=BLUE, alpha=0.06, lw=0)
            ax.axvspan(r.duration_s, 30, color=ORANGE, alpha=0.06, lw=0)
            ax.axvspan(0, r.duration_s, color=RED, alpha=0.35, lw=0)
            ax.axhline(C.MOVE_THRESHOLD, color=GREY, lw=0.8, ls="--")
            ax.plot(x.t_rel_s, x.changed_px, "o-", ms=3, lw=1, color=INK)
            ax.hlines(b, -30, 0, color=BLUE, lw=2)
            ax.hlines(a, r.duration_s, 30, color=ORANGE, lw=2)
            ax.set_ylim(-ymax * 0.03, ymax)
            lab = ""
            if (r.n, roi) in st.index:
                s = st.loc[(r.n, roi)]
                lab = f"\nbefore: {s.before_state} | after (+30 s): {s.after_state} | response: {s.response}"
            ax.text(0.01, 0.97, f"mean before {b:.0f}  after {a:.0f}  Δ {a - b:+.0f}{lab}", transform=ax.transAxes,
                    fontsize=7, va="top", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
        axs[-1, 0].set_xlabel(f"time from stimulus onset (s); each point = change over the previous {C.LAG:g} s")
        axs[-1, 0].set_xlim(-31, 31)
        fig.suptitle(f"stimulus {r.n}: {pd.to_datetime(r.onset_time):%d/%m/%Y %H:%M:%S} ({r.phase}) - "
                     f"changed_px (dashed = movement threshold {C.MOVE_THRESHOLD})", fontsize=9)
        fig.tight_layout()
        save(fig, d / "per_stimulus" / f"{stim_name(r)}_pixels.png", dpi=100)
    for roi in rois:
        save(fig_animal(px, stim, roi), d / "per_animal" / f"{roi}_all_stimuli.png", dpi=100)
    means = px.groupby(["roi", "t_rel_s"]).changed_px.agg(["mean", "sem"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for roi in rois:
        m = means[means.roi == roi]
        ax.errorbar(m.t_rel_s, m["mean"], m["sem"], marker="o", ms=3, lw=1, capsize=2, label=roi)
    ax.axvspan(0, float(stim.duration_s.median()), color=RED, alpha=0.3, lw=0)
    ax.set_xlabel("time from stimulus onset (s)")
    ax.set_ylabel("changed_px (mean ± SEM)")
    ax.set_title(f"mean over the {len(stim)} stimuli", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    clean(ax)
    fig.tight_layout()
    save(fig, d / "mean_all_stimuli.png")


def before_after(stim, px):
    """Per animal x stimulus: mean changed_px before the onset / after the offset, moved before / after."""
    d = DIRS["ba"]
    info = stim.set_index("n")
    rows = []
    for (n, roi), x in px.groupby(["stimulus", "roi"]):
        du = float(info.loc[n, "duration_s"])
        b, a = mean_before_after(x, du)
        rows.append(dict(n=n, onset_time=info.loc[n, "onset_time"], phase=info.loc[n, "phase"], roi=roi,
                         stimulus_s=du, before=b, after=a, difference=a - b,
                         moved_before=bool((x[x.t_rel_s < 0].changed_px > C.MOVE_THRESHOLD).any()),
                         moved_after=bool((x[x.t_rel_s > du].changed_px > C.MOVE_THRESHOLD).any())))
    tab = pd.DataFrame(rows).sort_values(["roi", "n"])
    save_csv(tab, d / "before_after.csv", float_format="%.2f")
    rois = roi_order(tab.roi)
    # whole recording
    fig, axs = plt.subplots(2 * len(rois), 1, figsize=(13, 3.0 * len(rois) + 0.8), sharex=True, squeeze=False)
    axs = axs[:, 0]
    for k, r in enumerate(rois):
        t = tab[tab.roi == r]
        x = pd.to_datetime(t.onset_time)
        ax = axs[2 * k]
        ax.vlines(x, t.before, t.after, color=GREY, lw=1)
        ax.plot(x, t.before, "o", color=BLUE, ms=4, label="before")
        ax.plot(x, t.after, "o", color=ORANGE, ms=4, label="after")
        ax.set_ylabel(f"{r}\nchanged_px", fontsize=9)
        ax.legend(fontsize=8, loc="upper right", frameon=False)
        ax2 = axs[2 * k + 1]
        ax2.bar(x, t.difference, width=0.012, color=np.where(t.difference >= 0, ORANGE, BLUE))
        ax2.axhline(0, color=INK, lw=0.8)
        ax2.set_ylabel(f"{r}\nafter - before", fontsize=9)
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M"))
    fig.suptitle("changed_px: mean before / after each stimulus over the whole recording", fontsize=12)
    fig.tight_layout()
    save(fig, d / "before_after_whole_recording.png")
    # paired, per animal, day / night
    fig, axs = plt.subplots(1, len(rois), figsize=(3.6 * len(rois), 3.6), sharey=True, squeeze=False)
    for ax, roi in zip(axs[0], rois):
        for k, ph in enumerate(("day", "night")):
            t = tab[(tab.roi == roi) & (tab.phase == ph)]
            xb, xa = np.full(len(t), 2 * k), np.full(len(t), 2 * k + 1)
            ax.plot(np.c_[xb, xa].T, t[["before", "after"]].to_numpy().T, color=GREY, lw=0.5, alpha=0.6)
            ax.plot(xb, t.before, "o", color=BLUE, ms=3)
            ax.plot(xa, t.after, "o", color=ORANGE, ms=3)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["day\nbefore", "day\nafter", "night\nbefore", "night\nafter"], fontsize=8)
        ax.set_yscale("symlog", linthresh=10)
        ax.set_title(roi)
        clean(ax)
    axs[0, 0].set_ylabel("mean changed_px (-30..0 s / offset..+30 s)")
    fig.tight_layout()
    save(fig, d / "before_after_per_animal_day_night.png")
    summ = tab.groupby(["roi", "phase"]).agg(n=("n", "size"), before_mean=("before", "mean"),
                                             after_mean=("after", "mean"), difference_median=("difference", "median"),
                                             pct_moved_before=("moved_before", "mean"),
                                             pct_moved_after=("moved_after", "mean")).reset_index()
    summ[["pct_moved_before", "pct_moved_after"]] *= 100
    save_csv(summ, d / "before_after_summary.csv", float_format="%.1f")


# ---------------------------------------------------------------- 07 clips, 08 automatic scoring

def clips(stim):
    for r in stim.itertuples():
        src, dst = C.DIR_VIDEOS / r.clip, DIRS["clips"] / r.clip
        if r.clip and src.exists() and not (dst.exists() and dst.stat().st_size == src.stat().st_size):
            shutil.copy2(src, dst)


def auto_scoring():
    d = DIRS["auto"]
    for f in ["classification.csv", "summary.csv", "stats.csv", "stats_power.txt", "grid.png",
              "percentages.png", "moving_stimulus_vs_control.png"]:
        if (C.DIR_RESPONSES / f).exists():
            shutil.copy2(C.DIR_RESPONSES / f, d / f"responses_{f}")
    for f in sorted(C.DIR_STATES.glob("states*")):
        if f.suffix in (".csv", ".png"):
            shutil.copy2(f, d / f.name)


# ---------------------------------------------------------------- 09 manual scoring (Excel)

STATES = ["moving", "curled", "intermediate", "non curled", "no millipede", "unclear"]
RESPONSES = ["yes", "no", "active before", "unclear"]
MOVES = ["none", "head / antennae", "uncurling", "walking", "curling up", "other"]


def manual_scoring(stim, states, cls):
    """Excel sheet, one row per animal x stimulus; the automatic scoring is on a separate sheet (blind)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    out = DIRS["manual"] / "manual_scoring.xlsx"
    if out.exists():                                     # maybe already filled in: never overwrite
        out = DIRS["manual"] / f"manual_scoring_{dt.datetime.now():%Y%m%d_%H%M}.xlsx"
        log(f"manual_scoring.xlsx already exists: not overwritten, new sheet {out.name}")
    rois = roi_order(states.animal)
    kept = set(zip(states.stimulus, states.animal))      # animal x stimulus left after config.EXCLUDE
    pairs = [(r, roi) for r in stim.itertuples() for roi in rois if (r.n, roi) in kept]
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    for i, t in enumerate([
            "Manual scoring: one row = one animal x one stimulus.",
            "",
            "1. Open the video of the 'video' column (folder 07_stimulus_videos, clickable link).",
            "   Each video runs from -30 s to +30 s: the stimulus (STIMULUS banner) starts at 0:30.",
            f"   Red pixels = pixels that changed during the last {C.LAG:g} s.",
            f"   ROIs: {', '.join(rois)} (see 02_rois for which box is which ROI).",
            "2. Fill in the yellow columns (drop-down lists):",
            "   state_before  : state during the ~10 s before the stimulus",
            f"   response      : yes = still before AND clearly starts moving within {C.RESPONSE:g} s after; no = stays still;",
            "                   active before = was already moving (not judged); unclear = cannot tell",
            "   latency_s     : time from the stimulus onset to the first movement (s)",
            "   movement      : kind of the first movement after the stimulus",
            "   state_after   : state at +30 s",
            "3. Do not look at the 'Automatic' sheet before you are done (blind scoring),",
            "   then compare with the automatic scoring (steps 6 and 7).",
            "",
            "Grey rows = night (lights off)."], 1):
        ins.cell(i, 1, t)
    ins["A1"].font = Font(bold=True, size=13)
    ins.column_dimensions["A"].width = 110

    ws = wb.create_sheet("Scoring")
    ws.append(["id", "stimulus", "date", "stimulus_time", "phase", "animal", "video", "stimulus_in_video",
               "state_before", "response", "latency_s", "movement", "state_after", "comment", "scorer"])
    for r, roi in pairs:
        on = pd.to_datetime(r.onset_time)
        ws.append([f"{int(r.n):03d}_{roi}", int(r.n), on.strftime("%Y-%m-%d"), on.strftime("%H:%M:%S"),
                   r.phase, roi, r.clip, "0:30"] + [None] * 7)
    n = len(pairs) + 1
    grey_fill, yellow, night = (PatternFill("solid", fgColor=c) for c in ("DDDDDD", "FFF5C2", "EEEEEE"))
    for c in ws[1]:
        c.font, c.fill, c.alignment = Font(bold=True), grey_fill, Alignment(horizontal="center")
    for i in range(2, n + 1):
        is_night = ws.cell(i, 5).value == "night"
        for j in range(1, 16):
            if j >= 9:
                ws.cell(i, j).fill = yellow
            elif is_night:
                ws.cell(i, j).fill = night
        v = ws.cell(i, 7)
        v.hyperlink = f"../07_stimulus_videos/{v.value}"
        v.font = Font(color="0563C1", underline="single")
    lists = wb.create_sheet("Lists")
    for j, vals in enumerate([STATES, RESPONSES, MOVES], 1):
        for i, v in enumerate(vals, 2):
            lists.cell(i, j, v)
    lists.sheet_state = "hidden"
    for col, lst, k in [("I", "A", len(STATES)), ("M", "A", len(STATES)), ("J", "B", len(RESPONSES)),
                        ("L", "C", len(MOVES))]:
        dv = DataValidation(type="list", formula1=f"=Lists!${lst}$2:${lst}${k + 1}", allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")
    dv = DataValidation(type="decimal", operator="between", formula1="0", formula2="30", allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"K2:K{n}")
    for col, w in zip("ABCDEFGHIJKLMNO", [10, 9, 11, 13, 7, 7, 36, 10, 20, 12, 9, 16, 20, 40, 10]):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "I2"
    ws.auto_filter.ref = f"A1:O{n}"

    au = wb.create_sheet("Automatic")
    c6 = cls.assign(key=pd.to_datetime(cls.onset_time).dt.strftime("%Y-%m-%d %H:%M:%S")).set_index(["key", "roi"])
    st = states.set_index(["stimulus", "animal"])
    au.append(["id", "stimulus", "time", "animal", f"response_step6 (> {C.MOVE_THRESHOLD} px and x{C.RESPONSE_RATIO:g}, {C.RESPONSE:g} s)",
               "latency_step6_s", f"sham_step6 ({C.CONTROL:g} s)", "state_before_step7", "state_after_step7",
               "response_step7", "first_move_s"])
    for r, roi in pairs:
        key = pd.to_datetime(r.onset_time).strftime("%Y-%m-%d %H:%M:%S")
        a = c6.loc[(key, roi)] if (key, roi) in c6.index else None
        s = st.loc[(r.n, roi)]
        au.append([f"{int(r.n):03d}_{roi}", int(r.n), key, roi,
                   None if a is None else a.category,
                   None if a is None or pd.isna(a.latency_s) else float(a.latency_s),
                   None if a is None else a.control_category,
                   s.before_state, s.after_state, s.response,
                   None if pd.isna(s.first_move_after_s) else float(s.first_move_after_s)])
    for c in au[1]:
        c.font, c.fill = Font(bold=True), grey_fill
    for col in "ABCDEFGHIJK":
        au.column_dimensions[col].width = 18
    au.freeze_panes = "A2"
    wb.save(out)


# ---------------------------------------------------------------- README of the folder

def readme(inv, stim, states):
    summ = pd.read_csv(C.DIR_RESPONSES / "summary.csv")
    stt = pd.read_csv(C.DIR_STATES / "states_stats_before.csv")
    a = summ[(summ.animal == "all") & (summ.phase != "day + night")].set_index(["phase", "kind"])

    def cell(ph, kind):
        r = a.loc[(ph, kind)]
        return f"{int(r.n_response)}/{int(r.n_judged)} ({r.pct_response:.1f} %)"

    aw = stt[stt.outcome == "moving"]
    rows_states = "\n".join(
        f"| {r.animal} | {r.pct_day:.0f} % | {r.pct_night:.0f} % | {int(r.n_cycles_night_higher)}/{int(r.n_cycles)} "
        f"| {r.p_day_night:.3f} |" for r in aw.itertuples())
    excl = "\n".join(f"- {e['roi']}: {e['start']} to {e['end']} ({e.get('reason', '')})" for e in C.EXCLUDE) or "- none"
    txt = f"""# Arousal threshold in millipedes: final results

Generated by `src/step8_final_folder.py` on {dt.datetime.now():%Y-%m-%d %H:%M} from the outputs of steps 1-7.

**Experiment**: {len(inv)} videos ({inv.start.min():%d/%m/%Y %H:%M} to {inv.end.max():%d/%m/%Y %H:%M}),
{states.animal.nunique()} animals, one stimulus per hour (vibration of ~0.5 s with an LED visible in the video).
**{len(stim)} stimuli** kept, **{len(states)} animal x stimulus** pairs analysed. Day = {C.DAY[0]}-{C.DAY[1]}.

Excluded (config.EXCLUDE):
{excl}

| folder | content |
|---|---|
| `01_raw_videos/` | `videos.csv`: list of the videos (start, end, true fps, stimuli); the videos stay in `{C.DATA_DIR}`. `videos_preview.png`. |
| `02_rois/` | `rois.json`, one image per sequence with its ROIs (`rois_<sequence>.jpg`), `led_roi.png`, `segmentation_*.jpg` (animal segmented at -1 s and +30 s, step 7). |
| `03_led_timing/` | **`stimuli.csv`**: LED onset / offset (ms), duration, day / night, video, frame, clip name. `rejected_flashes.csv` with the reason. Overview and distributions. |
| `04_led_per_stimulus/` | LED -10..+10 s around every stimulus (`per_stimulus/`), gallery of all flashes, data. |
| `05_pixel_change/` | changed_px every {C.FIGURE_STEP:g} s, -30..+30 s: one figure per stimulus with all animals and their automatic state (`per_stimulus/`), one grid per animal (`per_animal/`), mean curve, data. |
| `06_before_after/` | mean changed_px before / after every stimulus, moved before / after, per animal and day / night. |
| `07_stimulus_videos/` | one clip per stimulus, -30..+30 s, moving pixels in red; the stimulus starts at **0:30**. |
| `08_automatic_scoring/` | `responses_*` (step 6: response vs sham stimulus, day / night, paired test) and `states_*` (step 7: moving / curled / intermediate / non curled / no millipede (posture from the trained image classifier), by hour, day vs night, tests). |
| `09_manual_scoring/` | **`manual_scoring.xlsx`**: one row per animal x stimulus, drop-down lists, link to the clip; automatic scoring on a separate sheet (score blind first). |

## Movement measure

Each frame is compared with the frame {C.LAG:g} s before (downscaled x{C.SCALE:g}, {C.BLUR}x{C.BLUR} blur, ROI median removed
so the LED flash does not count). **changed_px** = number of pixels that changed by more than {C.DIFF_THRESHOLD} grey
levels; a still animal gives 0. The animal moves when changed_px > {C.MOVE_THRESHOLD}. Figures: one point every
{C.FIGURE_STEP:g} s; classification: every {C.ANALYSIS_STEP:g} s (latency).

## Responses (step 6)

Response = still before the stimulus (changed_px <= {C.MOVE_THRESHOLD}, -{C.REST + C.LAG:g}..0 s), then within {C.RESPONSE:g} s after,
changed_px > {C.MOVE_THRESHOLD} AND >= {C.RESPONSE_RATIO:g} x its maximum before. Animals already moving are not judged. Control = the same
rule around a sham stimulus at {C.CONTROL:g} s (chance level).

| | stimulus | sham |
|---|---|---|
| day | {cell("day", "stimulus")} | {cell("day", "control")} |
| night | {cell("night", "stimulus")} | {cell("night", "control")} |

## States before the stimulus (step 7)

% moving ("no millipede" and "unknown" left out); test = exact sign-flip test on the day / night cycles (a stimulus is
not independent of the one an hour before, so the cycle is the unit; with 4 cycles per animal the smallest
possible p is 0.125).

| animal | day | night | cycles night > day | p |
|---|---|---|---|---|
{rows_states}
"""
    (FINAL / "README.md").write_text(txt, encoding="utf-8")


# ---------------------------------------------------------------- main

def build(copy_videos=True):
    """Builds the whole final folder (config.DIR_FINAL)."""
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    vids = list_videos()
    onsets, stim = load_stimuli(vids)
    px, states, cls = load_tables()
    log(f"{len(stim)} stimuli, {px.roi.nunique()} animals -> {FINAL}")
    log("01 raw videos")
    inv = raw_videos(vids, stim)
    log("02 ROIs")
    rois_images(onsets, vids)
    log("03/04 LED")
    led = load_led()
    led_timing(onsets, stim, led)
    led_per_stimulus(stim, led)
    del led
    log("05 pixel change")
    pixel_figures(stim, px, states)
    log("06 before / after")
    before_after(stim, px)
    if copy_videos:
        log("07 clips")
        clips(stim)
    log("08 automatic scoring")
    auto_scoring()
    log("09 manual scoring")
    manual_scoring(stim, states, cls)
    readme(inv, stim, states)
    log(f"done -> {FINAL}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-videos", action="store_true", help="do not copy the step-5 clips")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    build(copy_videos=not args.no_videos)


if __name__ == "__main__":
    sys.exit(main())
