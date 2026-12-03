"""Step 6: did each animal respond to each stimulus? Day vs night, compared with a sham stimulus.

For every stimulus and animal:
  baseline         max of changed_px from -REST s to 0 s (values at t cover t-2..t, so REST = 8 s
                   covers -10..0 s)
  peak             max of changed_px in (0, RESPONSE] s; ratio = peak / max(baseline, 10)
  "active before"  baseline > MOVE_THRESHOLD (100): the animal was already moving, i.e. already
                   awake; whether the stimulus wakes it up cannot be asked -> not judged
  "response"       still before, and at least one sample in (0, RESPONSE] s with
                   changed_px > MOVE_THRESHOLD AND >= RESPONSE_RATIO (3) x the baseline
  "no response"    still before, and no such sample
  latency          first such sample after the stimulus (upper bound, at the sampling step)
The ratio condition: "still" allows small movements below 100 pixels (antennae, head). Without it,
an animal at 77 pixels before that reaches 123 after would count as woken up, while it barely
changed. With it, the animal must move clearly more than it did just before. The former rule
(no ratio condition) is kept in sensitivity() for comparison (ratio=None).
Control ("sham stimulus"): exactly the same computation centred on CONTROL (-20 s), where there
is no stimulus. It gives the chance that a still animal starts moving on its own in a window of
the same length. A real response = % response clearly above the control.
Day / night: from the clock time of the stimulus (DAY). The image has the same brightness day and
night (infrared camera), so check the room light schedule.

    python src/step6_responses.py

Animal x periods listed in config.EXCLUDE are left out.

Outputs (config.DIR_RESPONSES): classification.csv, summary.csv, stats.csv (paired test stimulus vs
sham), stats_power.txt, grid.png, percentages.png, moving_stimulus_vs_control.png
"""
import numpy as np
import pandas as pd

import config as C
from common import drop_excluded, phase, roi_order

COLOURS = {"response": "#e07b28", "no response": "#2a6fdb", "active before": "#bbbbbb", "missing data": "#ffffff"}
INK = "#333333"


def classify_one(x, t0, thr, rest, resp, ratio=C.RESPONSE_RATIO, measure="changed_px"):
    """-> (category, latency_s, baseline, peak). ratio=None: former rule (no ratio condition)."""
    before = x[(x.t_rel_s >= t0 - rest) & (x.t_rel_s <= t0)][measure].dropna()
    after = x[(x.t_rel_s > t0) & (x.t_rel_s <= t0 + resp)].dropna(subset=[measure]).sort_values("t_rel_s")
    if before.empty or after.empty:
        return "missing data", np.nan, np.nan, np.nan
    base, peak = float(before.max()), float(after[measure].max())
    if base > thr:                       # already moving: already awake, cannot be woken up
        return "active before", np.nan, base, peak
    hit = after[after[measure] > thr]
    if ratio is not None:
        hit = hit[hit[measure] >= ratio * base]
    if hit.empty:
        return "no response", np.nan, base, peak
    return "response", float(hit.t_rel_s.iloc[0] - t0), base, peak


def classify(d, thr=None, rest=None, resp=None, control=None, ratio=C.RESPONSE_RATIO):
    thr = C.MOVE_THRESHOLD if thr is None else thr
    rest, resp = rest or C.REST, resp or C.RESPONSE
    control = C.CONTROL if control is None else control
    if control - rest < d.t_rel_s.min() - 1e-6:
        raise ValueError("The control window starts before the measured window: use a later CONTROL")
    rows = []
    for (t_on, r), x in d.groupby(["onset_time", "roi"]):
        cat, lat, base, peak = classify_one(x, 0, thr, rest, resp, ratio)
        cat_c, _, base_c, peak_c = classify_one(x, control, thr, rest, resp, ratio)
        rows.append(dict(onset_time=t_on, sequence=x.sequence.iloc[0], roi=r, phase=phase(pd.to_datetime(t_on)),
                         category=cat, latency_s=lat, baseline=base, peak=peak,
                         ratio=round(peak / max(base, 10), 2) if peak == peak else np.nan,
                         moving_before=bool(base > thr),
                         control_category=cat_c, control_baseline=base_c, control_peak=peak_c,
                         control_ratio=round(peak_c / max(base_c, 10), 2) if peak_c == peak_c else np.nan,
                         control_moving_before=bool(base_c > thr)))
    return pd.DataFrame(rows).sort_values(["onset_time", "roi"])


def wilson(k, n):
    """95 % confidence interval of a proportion (Wilson), in %."""
    if n == 0:
        return np.nan, np.nan
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    e = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * max(0.0, c - e), 100 * min(1.0, c + e)


def summarise(tab):
    rows = []
    for animal in sorted(tab.roi.unique()) + ["all"]:
        a = tab if animal == "all" else tab[tab.roi == animal]
        for ph in ("day", "night", "day + night"):
            s = a if ph == "day + night" else a[a.phase == ph]
            for kind, col in (("stimulus", "category"), ("control", "control_category")):
                judged = s[col].isin(["response", "no response"])
                n, k = int(judged.sum()), int((s[col] == "response").sum())
                lo, hi = wilson(k, n)
                mb = "moving_before" if kind == "stimulus" else "control_moving_before"
                rows.append(dict(animal=animal, phase=ph, kind=kind, n_stimuli=len(s),
                                 n_moving_before=int(s[mb].sum()), n_judged=n,
                                 n_response=k, pct_response=100 * k / n if n else np.nan, ci_low=lo, ci_high=hi,
                                 median_latency_s=s.latency_s[s.category == "response"].median()
                                 if kind == "stimulus" else np.nan))
    return pd.DataFrame(rows)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value: b, c = discordant pairs (binomial test, p = 0.5)."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def stats(tab):
    """Stimulus vs sham, PAIRED test (same animal, same hour): exact McNemar on the trials judged for
    both the stimulus and the sham.
      b = response to the stimulus but not to the sham, c = the reverse; p from b vs c only.
    Difference = % response stimulus - % response sham on these paired trials (percentage points)."""
    rows = []
    judged = ["response", "no response"]
    for animal in sorted(tab.roi.unique()) + ["all"]:
        a = tab if animal == "all" else tab[tab.roi == animal]
        for ph in ("day", "night", "day + night"):
            s = a if ph == "day + night" else a[a.phase == ph]
            s = s[s.category.isin(judged) & s.control_category.isin(judged)]
            st, sh = s.category == "response", s.control_category == "response"
            b, c = int((st & ~sh).sum()), int((~st & sh).sum())
            n = len(s)
            p = mcnemar_exact(b, c)
            rows.append(dict(animal=animal, phase=ph, n_paired=n, response_stimulus=int(st.sum()),
                             response_sham=int(sh.sum()),
                             pct_stimulus=round(100 * st.mean(), 1) if n else np.nan,
                             pct_sham=round(100 * sh.mean(), 1) if n else np.nan,
                             difference_pts=round(100 * (st.mean() - sh.mean()), 1) if n else np.nan,
                             only_stimulus=b, only_sham=c, p_mcnemar=round(p, 3), significance=stars(p)))
    return pd.DataFrame(rows)


def detectable_effect(tab, alpha=0.05, power=0.8, n_sim=2000, seed=0):
    """Smallest response rate to the stimulus that this data set would detect (McNemar, all animals,
    day + night) with the given power, assuming the sham rate observed here. Simulation."""
    judged = ["response", "no response"]
    s = tab[tab.category.isin(judged) & tab.control_category.isin(judged)]
    n, base = len(s), (s.control_category == "response").mean()
    rng = np.random.default_rng(seed)
    for extra in np.arange(0.01, 0.5, 0.01):
        p_st = min(1.0, base + extra)
        hits = 0
        for _ in range(n_sim // 4):
            st, sh = rng.random(n) < p_st, rng.random(n) < base
            hits += mcnemar_exact(int((st & ~sh).sum()), int((~st & sh).sum())) < alpha
        if hits / (n_sim // 4) >= power:
            return dict(n_paired=n, pct_sham=round(100 * base, 1), detectable_pct_stimulus=round(100 * p_st, 1))
    return dict(n_paired=n, pct_sham=round(100 * base, 1), detectable_pct_stimulus=np.nan)


def sensitivity(d, thresholds=(50, 100, 200, 500), windows=(5, 15), ratios=(None, 2, 3, 5)):
    """% response (stimulus vs control, all animals, day + night) for several settings:
    a conclusion that only holds for one setting is not a conclusion.
    ratio None = former rule (still before, then > threshold, no ratio condition)."""
    rows = []
    for ratio in ratios:
        for thr in thresholds:
            for w in windows:
                tab = classify(d, thr=thr, resp=w, ratio=ratio)
                s = summarise(tab)
                s = s[(s.animal == "all") & (s.phase == "day + night")].set_index("kind")
                p = stats(tab)
                p = p[(p.animal == "all") & (p.phase == "day + night")].iloc[0]
                rows.append(dict(rule="no ratio (former)" if ratio is None else f"ratio >= {ratio:g}",
                                 move_threshold=thr, response_window_s=w,
                                 stimulus=f"{s.loc['stimulus', 'n_response']}/{s.loc['stimulus', 'n_judged']} "
                                          f"({s.loc['stimulus', 'pct_response']:.1f} %)",
                                 control=f"{s.loc['control', 'n_response']}/{s.loc['control', 'n_judged']} "
                                         f"({s.loc['control', 'pct_response']:.1f} %)",
                                 p_mcnemar=p.p_mcnemar))
    return pd.DataFrame(rows)


def run(d):
    import matplotlib.pyplot as plt
    d = drop_excluded(d)
    tab = classify(d)
    summ = summarise(tab)
    C.DIR_RESPONSES.mkdir(parents=True, exist_ok=True)
    tab.to_csv(C.DIR_RESPONSES / "classification.csv", index=False, float_format="%.2f")
    summ.to_csv(C.DIR_RESPONSES / "summary.csv", index=False, float_format="%.1f")
    st = stats(tab)
    st.to_csv(C.DIR_RESPONSES / "stats.csv", index=False)
    det = detectable_effect(tab)
    with open(C.DIR_RESPONSES / "stats_power.txt", "w") as f:
        f.write(f"Paired trials (all animals, day + night): {det['n_paired']}; response to the sham: "
                f"{det['pct_sham']} %.\nWith these data, a response rate to the stimulus of "
                f"{det['detectable_pct_stimulus']} % or more would be detected (exact McNemar, alpha 0.05, "
                f"power 80 %, simulation).\n")
    for name, fig in (("grid", fig_grid(tab)), ("percentages", fig_percentages(summ, st)),
                      ("moving_stimulus_vs_control", fig_moving_fraction(d, tab, st, det))):
        fig.savefig(C.DIR_RESPONSES / f"{name}.png", dpi=110)
        plt.close(fig)
    return tab, summ


# ---------------------------------------------------------------- figures

def fig_grid(tab):
    """Every stimulus (columns, in time order) x animal (rows), coloured by category; night shaded."""
    import matplotlib.pyplot as plt
    rois = sorted(tab.roi.unique())
    stims = sorted(tab.onset_time.unique())
    fig, ax = plt.subplots(figsize=(max(10, 0.28 * len(stims) + 2), 1.0 * len(rois) + 2.2))
    for j, o in enumerate(stims):
        if phase(pd.to_datetime(o)) == "night":
            ax.axvspan(j - 0.5, j + 0.5, color="0.15", alpha=0.10, lw=0)
        for i, r in enumerate(rois):
            c = tab[(tab.onset_time == o) & (tab.roi == r)]
            if len(c):
                ax.add_patch(plt.Rectangle((j - 0.42, i - 0.38), 0.84, 0.76, color=COLOURS[c.category.iloc[0]],
                                           ec="0.6", lw=0.4))
    ax.set_xlim(-0.6, len(stims) - 0.4)
    ax.set_ylim(len(rois) - 0.5, -0.5)
    ax.set_yticks(range(len(rois)))
    ax.set_yticklabels(rois)
    ax.set_xticks(range(len(stims)))
    ax.set_xticklabels([pd.to_datetime(o).strftime("%d/%m %Hh") for o in stims], rotation=90, fontsize=7)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[k], ec="0.6") for k in ("response", "no response", "active before")]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="0.15", alpha=0.10))
    ax.legend(handles, ["response", "no response", "active before (not judged)", "night"], ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False, fontsize=9)
    ax.set_title(f"Response of each animal to each stimulus (time order): still before, then changed_px > "
                 f"{C.MOVE_THRESHOLD} and >= {C.RESPONSE_RATIO:g} x the level before, within {C.RESPONSE:g} s")
    fig.tight_layout()
    return fig


def fig_percentages(summ, st=None):
    """% response day / night, stimulus vs control, with 95 % CI and k/n."""
    import matplotlib.pyplot as plt
    s = summ[summ.phase != "day + night"]
    groups = list(dict.fromkeys(s.animal))
    fig, ax = plt.subplots(figsize=(1.9 * len(groups) + 2, 4.6))
    width = 0.2
    series = [("day", "stimulus", "#e07b28", None), ("day", "control", "#e07b28", "//"),
              ("night", "stimulus", "#5b3a8c", None), ("night", "control", "#5b3a8c", "//")]
    for i, (ph, kind, col, hatch) in enumerate(series):
        x = np.arange(len(groups)) + (i - 1.5) * width
        r = s[(s.phase == ph) & (s.kind == kind)].set_index("animal").reindex(groups)
        h = r.pct_response.values
        ax.bar(x, h, width * 0.92, color=col if hatch is None else "white", edgecolor=col, hatch=hatch,
               lw=1.2, label=f"{ph}, {kind}")
        err = np.clip(np.vstack([h - r.ci_low.values, r.ci_high.values - h]), 0, None)
        ax.errorbar(x, h, yerr=err, fmt="none", ecolor=INK, lw=0.8, capsize=2)
        for xi, hi, k, n in zip(x, h, r.n_response.values, r.n_judged.values):
            if n == n and n > 0:
                ax.text(xi, (hi if hi == hi else 0) + 2, f"{int(k)}/{int(n)}", ha="center", fontsize=6.5,
                        rotation=90, va="bottom")
    if st is not None:                                       # paired test stimulus vs sham, per pair of bars
        for gi, g in enumerate(groups):
            for j, ph in enumerate(("day", "night")):
                row = st[(st.animal == g) & (st.phase == ph)]
                if not len(row):
                    continue
                row = row.iloc[0]
                x0, x1 = gi + (2 * j - 1.5) * width, gi + (2 * j - 0.5) * width
                top = s[(s.animal == g) & (s.phase == ph)].ci_high.max()
                y = (top if top == top else 0) + 6
                ax.plot([x0, x0, x1, x1], [y - 2, y, y, y - 2], color=INK, lw=0.8)
                ax.text((x0 + x1) / 2, y + 1, f"{row.significance}\np={row.p_mcnemar:.2f}", ha="center",
                        va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylabel("% stimuli with a response\n(animals still before)")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=8, ncol=2, frameon=False, loc="upper left")
    ax.set_title(f"stimulus vs control (same computation at {C.CONTROL:g} s, no stimulus); bars = 95 % CI\n"
                 "p = exact McNemar test, paired (same animal, same hour); n.s. = not significant (p >= 0.05)",
                 fontsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    return fig


def fig_moving_fraction(d, tab, st=None, det=None, measure="changed_px", after=15):
    """% of still animals that are moving at each time, around the stimulus and around the sham.

    Only the "before" window is used to select the animals (still from -REST to 0: moving_before
    False), nothing after,
    so there is no selection bias: if the stimulus wakes the animals, the red curve rises above the
    grey one after 0. Shaded = 95 % CI (Wilson). The sham window stops before the real stimulus."""
    import matplotlib.pyplot as plt
    thr = C.MOVE_THRESHOLD
    rois = roi_order(d.roi) + ["all"]
    after = min(after, -C.CONTROL - C.LAG - 1)              # the sham curve must not reach the real stimulus
    fig, axs = plt.subplots(len(rois), 1, figsize=(9, 2.3 * len(rois)), sharex=True, squeeze=False)
    for ax, r in zip(axs[:, 0], rois):
        for ref, mb, col, label in ((0, "moving_before", "#d62728", "stimulus"),
                                    (C.CONTROL, "control_moving_before", "0.45", f"control (sham at {C.CONTROL:g} s)")):
            keep = tab[~tab[mb]]
            if r != "all":
                keep = keep[keep.roi == r]
            x = d.merge(keep[["onset_time", "roi"]], on=["onset_time", "roi"])
            x = x.assign(t=(x.t_rel_s - ref).round(2))
            x = x[x.t.between(-C.REST - C.LAG, after)]
            g = (x[measure] > thr).groupby(x.t)
            k, n = g.sum(), g.size()
            pct = 100 * k / n
            ci = np.array([wilson(a, b) for a, b in zip(k, n)])
            ax.fill_between(pct.index, ci[:, 0], ci[:, 1], color=col, alpha=0.15, lw=0)
            ax.plot(pct.index, pct, color=col, lw=1.6, label=f"{label}, n = {len(keep)} still")
        ax.axvline(0, color="k", ls="--", lw=0.8)
        ax.axvspan(-C.REST, 0, color="0.9", lw=0, zorder=0)
        if st is not None:
            row = st[(st.animal == r) & (st.phase == "day + night")].iloc[0]
            ax.text(0.99, 0.95, f"response within {C.RESPONSE:g} s (paired trials): stimulus "
                    f"{row.response_stimulus}/{row.n_paired} ({row.pct_stimulus:.1f} %)  vs  sham "
                    f"{row.response_sham}/{row.n_paired} ({row.pct_sham:.1f} %)\n"
                    f"McNemar p = {row.p_mcnemar:.2f}  ->  {row.significance}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    fontweight="bold" if row.significance != "n.s." else "normal",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"))
        ax.set_ylim(0, 40)
        ax.set_ylabel(f"{r}\n% moving", fontsize=8)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[-1, 0].set_xlabel("time from stimulus / from sham (s)")
    fig.suptitle(f"% of still animals moving (changed_px > {thr}); grey band = stillness required before; "
                 "shaded = 95 % CI", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    if det is not None and det["detectable_pct_stimulus"] == det["detectable_pct_stimulus"]:
        fig.text(0.5, 0.008, f"With {det['n_paired']} paired trials, a response rate to the stimulus of "
                 f">= {det['detectable_pct_stimulus']:g} % (vs {det['pct_sham']:g} % spontaneous) would have been "
                 "detected (exact McNemar, alpha 0.05, power 80 %).", ha="center", fontsize=8, style="italic")
    return fig


if __name__ == "__main__":
    import step4_pixel_change
    tab, summ = run(step4_pixel_change.load())
    print(summ[["animal", "phase", "kind", "n_stimuli", "n_moving_before", "n_judged", "n_response",
                "pct_response", "median_latency_s"]].round(1).to_string(index=False))
