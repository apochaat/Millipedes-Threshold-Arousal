"""Step 2: onsets and offsets of the stimulus LED, detected on the step-1 curve.

Method (each video separately):
  1. baseline = running median of the brightness (baseline_window, 3 s): it follows slow
     changes but not a short flash;
  2. signal = grey - baseline; local noise = robust SD (MAD) over noise_window (60 s);
  3. candidate = signal above max(min_amplitude, k x local noise);
  4. amplitude A = plateau; onset / offset = crossing of A/2 going up / down (interpolated
     between frames, so better than one-frame precision);
  5. kept if min_duration <= duration <= max_duration and the level is the same before and after.
Quality: "ok" or "doubtful" (low signal/noise, unusual duration, off schedule...) with the reason.

    python src/step2_onsets.py

Output (config.DIR_ONSETS): onsets.csv
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import config as C


def crossing(t, r, i0, i1, level):
    if r[i1] == r[i0]:
        return t[i1]
    return t[i0] + (level - r[i0]) / (r[i1] - r[i0]) * (t[i1] - t[i0])


def clock(t_abs0, t0_s, t_s):
    return (pd.Timestamp(t_abs0) + pd.Timedelta(seconds=t_s - t0_s)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def detect_video(d, a, fps):
    g = d.grey.to_numpy(float)
    t = d.abs_time_s.to_numpy(float)
    n = len(g)
    w_base = max(3, int(round(a.baseline_window * fps)) | 1)
    w_noise = max(31, int(round(a.noise_window * fps)) | 1)
    base = pd.Series(g).rolling(w_base, center=True, min_periods=1).median().to_numpy()
    r = g - base
    dev = pd.Series(np.abs(r)).rolling(w_noise, center=True, min_periods=1).median().to_numpy()
    noise = np.maximum(1.4826 * dev, 1e-3)
    thr = np.maximum(a.min_amplitude, a.k * noise)

    above = r > thr
    starts = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    ends = np.flatnonzero(above[:-1] & ~above[1:]) + 1
    if above[0]:
        starts = np.r_[0, starts]
    if above[-1]:
        ends = np.r_[ends, n]
    runs = []
    for s, e in zip(starts, ends):
        if runs and s - runs[-1][1] <= 2:      # pieces separated by <= 2 frames are merged
            runs[-1][1] = e
        else:
            runs.append([s, e])

    margin = int(round(1.0 * fps))
    res = []
    for s, e in runs:
        A = float(np.median(r[s:e])) if e - s >= 3 else float(r[s:e].max())
        A = max(A, float(r[s:e].max()) * 0.5)
        half = A / 2
        i = int(s + np.argmax(r[s:e]))
        on = i
        while on > 0 and r[on - 1] >= half and i - on < 10 * margin:
            on -= 1
        off = i
        while off < n - 1 and r[off + 1] >= half and off - i < 10 * margin:
            off += 1
        if on == 0 or off == n - 1:
            continue
        t_on = crossing(t, r, on - 1, on, half)
        t_off = crossing(t, r, off, off + 1, half)
        duration = t_off - t_on
        if not (a.min_duration <= duration <= a.max_duration):
            continue
        before = g[max(0, on - 2 * margin):max(1, on - 2)]
        after = g[min(n - 1, off + 3):min(n, off + 2 * margin)]
        if len(before) < 3 or len(after) < 3:
            continue
        jump = float(np.median(after) - np.median(before))
        if abs(jump) > max(2.0, 0.4 * A):      # lasting change: not a flash
            continue
        b = float(np.median(noise[on:off + 1]))
        res.append(dict(video=d.video.iloc[0], onset_frame=int(d.frame.iloc[on]),
                        onset_time=clock(d.abs_time.iloc[0], t[0], t_on), onset_s=round(t_on, 4),
                        offset_frame=int(d.frame.iloc[off]),
                        offset_time=clock(d.abs_time.iloc[0], t[0], t_off), offset_s=round(t_off, 4),
                        duration_s=round(duration, 3), amplitude=round(A, 2), snr=round(A / b, 1),
                        level_jump=round(jump, 2), grey_before=round(float(np.median(before)), 2)))
    return res, base


def qualify(df, a):
    df = df.sort_values("onset_s").reset_index(drop=True)
    df.insert(0, "n", np.arange(1, len(df) + 1))
    df["interval_s"] = df.onset_s.diff().round(2)
    med_dur = df.duration_s.median()
    t = df.onset_s.to_numpy()
    reasons, quality = [], []
    for i, row in df.iterrows():
        rr = []
        on_schedule = True
        if row.snr < a.min_snr:
            rr.append(f"low signal/noise ({row.snr})")
        if abs(row.duration_s - med_dur) > 0.15:
            rr.append(f"unusual duration ({row.duration_s} s, median {med_dur:.2f})")
        if abs(row.level_jump) > 1.0:
            rr.append(f"different level before/after ({row.level_jump:+.1f})")
        others = np.delete(t, i) - t[i]
        close = int(np.sum(np.abs(others) < a.tolerance * 4))
        if close:
            rr.append(f"{close} other flash(es) within {a.tolerance * 4:.0f} s")
        if a.period and len(t) > 1:
            on_schedule = any(np.any(np.abs(np.abs(others) - k * a.period) < a.tolerance) for k in (1, 2))
            if not on_schedule:
                rr.append("off schedule (no flash 1 h or 2 h before/after)")
        if len(rr) == 1 and "within" in rr[0] and on_schedule:   # clean, on schedule, artefacts around
            quality.append("ok")
            rr = [f"ok but disturbance around ({rr[0]})"]
        else:
            quality.append("doubtful" if rr else "ok")
        reasons.append("; ".join(rr))
    df["quality"] = quality
    df["reason"] = reasons
    if a.period:
        keep_one_per_burst(df, a)
    return df


def keep_one_per_burst(df, a):
    """Several clean flashes a few seconds apart (e.g. a test burst when the experiment starts) can
    all look on schedule within the tolerance. Within such a burst only the 'ok' flash closest to
    the hourly schedule stays 'ok'; the others become 'doubtful'."""
    t = df.onset_s.to_numpy()

    def schedule_error(i):
        others = np.delete(t, i) - t[i]
        far = np.abs(others[np.abs(others) > a.tolerance * 4])
        if not len(far):
            return np.inf
        return float(np.min(np.abs(far - np.round(far / a.period) * a.period)))

    ok = df.index[df.quality == "ok"].to_numpy()
    for i in ok:
        burst = [j for j in ok if abs(t[j] - t[i]) < a.tolerance * 4]
        if len(burst) < 2:
            continue
        best = min(burst, key=schedule_error)
        if i != best:
            df.loc[i, "quality"] = "doubtful"
            df.loc[i, "reason"] = (f"extra flash in a burst (flash {df.n[best]} is closer to the schedule); "
                                   + df.reason[i])


def run(curve=None):
    """Detects the stimuli on the step-1 curve. Returns (onsets, curve with a 'baseline' column)."""
    import step1_led
    a = SimpleNamespace(**C.ONSETS)
    curve = step1_led.load() if curve is None else curve
    curve = curve.sort_values("abs_time_s", kind="stable").reset_index(drop=True)
    found, base = [], np.empty(len(curve))
    for _, d in curve.groupby("video", sort=False):
        dt_med = float(np.median(np.diff(d.abs_time_s.to_numpy()[:1000])))
        res, b = detect_video(d, a, 1 / dt_med if dt_med > 0 else 15)
        base[d.index.to_numpy()] = b
        found += res
    if not found:
        raise RuntimeError("No stimulus found: lower ONSETS['min_amplitude'] or ONSETS['k'] in config.py")
    det = qualify(pd.DataFrame(found), a)
    C.DIR_ONSETS.mkdir(parents=True, exist_ok=True)
    det.to_csv(C.DIR_ONSETS / "onsets.csv", index=False)
    curve["baseline"] = base
    return det, curve


def load():
    return pd.read_csv(C.DIR_ONSETS / "onsets.csv")


# ---------------------------------------------------------------- quality control

def summary(det):
    """Key numbers, to compare with what is expected (1 stimulus per hour, ~0.5 s each)."""
    ok = det[det.quality == "ok"]
    per_video = det.groupby("video").quality.value_counts().unstack(fill_value=0)
    per_video.index = [v[-30:] for v in per_video.index]
    txt = (f"{len(det)} stimuli: {len(ok)} ok, {len(det) - len(ok)} doubtful\n"
           f"duration: median {det.duration_s.median():.3f} s (min {det.duration_s.min():.3f}, "
           f"max {det.duration_s.max():.3f})\n"
           f"amplitude: median {det.amplitude.median():.1f} grey levels, median signal/noise {det.snr.median():.0f}\n"
           f"interval between ok stimuli: median {ok.onset_s.diff().median():.1f} s")
    return txt, per_video


def fig_overview(curve, det):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(15, 3.6))
    ax.plot(curve.abs_time_s / 3600, curve.grey - curve.baseline, ",", c="0.5", alpha=0.5)
    for _, row in det.iterrows():
        ax.plot(row.onset_s / 3600, row.amplitude, "v", c="tab:red" if row.quality == "ok" else "tab:orange", ms=5)
    ax.set_ylim(-15, max(30, det.amplitude.max() * 1.2))
    ax.set_xlabel(f"hours since {pd.Timestamp(curve.abs_time.iloc[0]):%d/%m %H:%M}")
    ax.set_ylabel("grey - baseline")
    n_ok = int((det.quality == "ok").sum())
    ax.set_title(f"{len(det)} stimuli: {n_ok} ok (red), {len(det) - n_ok} doubtful (orange)")
    fig.tight_layout()
    return fig


def fig_gallery(curve, det, ncol=8):
    """Every flash zoomed in: a clean step, onset (green) and offset (red) at half height."""
    import matplotlib.pyplot as plt
    nrow = int(np.ceil(len(det) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.1 * ncol, 1.8 * nrow), squeeze=False)
    ts, g = curve.abs_time_s.to_numpy(), curve.grey.to_numpy()
    for ax, (_, row) in zip(axs.flat, det.iterrows()):
        i0, i1 = np.searchsorted(ts, [row.onset_s - 1.5, row.onset_s + 1.5 + row.duration_s])
        c = "k" if row.quality == "ok" else "tab:orange"
        ax.plot(ts[i0:i1] - row.onset_s, g[i0:i1], ".-", ms=2, lw=0.6, c=c)
        ax.axvline(0, c="tab:green", lw=0.8)
        ax.axvline(row.duration_s, c="tab:red", lw=0.8)
        ax.set_title(f"{row.n}  {row.onset_time[5:16]}", fontsize=7, color=c)
        ax.tick_params(labelsize=6)
    for ax in list(axs.flat)[len(det):]:
        ax.axis("off")
    fig.suptitle("each flash: onset (green), offset (red); s from onset; orange = doubtful", fontsize=9)
    fig.tight_layout()
    return fig


def fig_distributions(det):
    """Duration, amplitude, signal/noise and interval: the 'ok' flashes must form a tight group."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(15, 2.8))
    for ax, col in zip(axs, ["duration_s", "amplitude", "snr", "interval_s"]):
        for q, c in (("ok", "k"), ("doubtful", "tab:orange")):
            v = det.loc[det.quality == q, col].dropna()
            if len(v):
                ax.hist(v, bins=30, color=c, alpha=0.6, label=q)
        ax.set_xlabel(col)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    det, _ = run()
    txt, per_video = summary(det)
    print(txt)
    print(per_video)
