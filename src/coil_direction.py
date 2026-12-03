"""Direction of coiling (clockwise / counterclockwise) of the coiled animals, SCORED BY HAND, and how it
changes over time.

Definition (seen from above, as in the video): follow the body FROM THE HEAD (in the centre of the coil)
TO THE TAIL (outside); the body turns either clockwise or counterclockwise on the screen.

Observations: one per stimulus x animal, at -1 s before the stimulus, when the animal is still and
curled or intermediate (before_state in states.csv, step 7). Each observation is scored by hand
(label): the crop at -1 s is shown, keys 1 clockwise, 2 counterclockwise, 3 unclear, 4 not coiled.
Labels made earlier at other times before the stimulus (-30 .. -1 s, same stimulus and animal, animal
still) are used when there is none at -1 s: the label closest to -1 s.

Why no model: an image classifier was tried (MobileNetV3 features + logistic regression, with mirrored
crops). When it decided it was right, but it decided for only 18 % of the counterclockwise coils
against 34 % of the clockwise ones, so its % clockwise was strongly biased upwards (e.g. roi2: 17
counterclockwise stimuli by hand, none in the predictions).

Analysis over time:
  - per animal: % clockwise. Successive stimuli of one animal are not independent (an animal often
    stays coiled the same way for hours), so the preference test counts BOUTS: runs of successive
    observations with the same direction; exact binomial test of the bouts' directions vs 50 %.
    n_switches = number of direction changes.
  - day vs night: % clockwise per day / night cycle, exact sign-flip test on the cycle differences
    (as step 7; with 4 cycles per animal the smallest possible p is 0.125).
  - figures: direction of each animal at every stimulus over the whole recording, and % clockwise by
    hour of the day.

    python src/coil_direction.py label      # every observation not scored yet (resumable)
    python src/coil_direction.py analyse    # tables and figures over time

Outputs (config.DIR_STATES / "coil_direction"): labels.csv, photos/, coil_direction.csv (one row per
stimulus x animal), coil_stats.csv, coil_timeline.png, coil_by_hour.png.
"""
import argparse

import cv2
import numpy as np
import pandas as pd

import config as C
import curl_classifier_claude as CC
import posture_classifier as PC
from common import hours, save_csv

DIR = C.DIR_STATES / "coil_direction"
LABELS = DIR / "labels.csv"
CW, CCW, UNCLEAR, NOT_COILED, NOT_SCORED = "clockwise", "counterclockwise", "unclear", "not coiled", "not scored"
T_ANALYSIS = -1.0                          # s, time point of the analysis (= "before" in states.csv)
STILL_COILED = ("curled", "intermediate")  # before_state values scored for direction
LABEL_COLS = ["sample_id", "stimulus", "animal", "t_rel_s", "label", "labeled_at", "image"]
COLOURS = {CW: "#D9622B", CCW: "#1F6FB4", UNCLEAR: "#BBBBBB", NOT_SCORED: "#E3C84F"}
KEYS = {ord("1"): CW, ord("r"): CW, ord("R"): CW, ord("2"): CCW, ord("l"): CCW, ord("L"): CCW,
        ord("3"): UNCLEAR, ord("4"): NOT_COILED}


def read_labels():
    return pd.read_csv(LABELS) if LABELS.exists() else pd.DataFrame(columns=LABEL_COLS)


def observations():
    """Stimulus x animal still and coiled at T_ANALYSIS (states.csv)."""
    f = C.DIR_STATES / "states.csv"
    if not f.exists():
        raise SystemExit("Run step 7 first (step7_states.run()).")
    s = pd.read_csv(f)
    s = s[s.before_state.isin(STILL_COILED)]
    return s[["stimulus", "onset_time", "phase", "animal", "before_clock_time", "before_state", "before_posture"]]


def directions(lab=None):
    """Hand direction of every (stimulus, animal): label at -1 s, else the label closest to -1 s among
    the labels before the stimulus. Clockwise / counterclockwise win over unclear at equal distance."""
    lab = read_labels() if lab is None else lab
    lab = lab[lab.t_rel_s <= 0].copy()
    if lab.empty:
        return {}
    lab["dist"] = (lab.t_rel_s - T_ANALYSIS).abs()
    lab["rank"] = lab.label.map({CW: 0, CCW: 0, NOT_COILED: 0}).fillna(1)
    lab = lab.sort_values(["stimulus", "animal", "dist", "rank"]).drop_duplicates(["stimulus", "animal"])
    return {(int(r.stimulus), r.animal): r.label for r in lab.itertuples()}


# ---------------------------------------------------------------- labelling window

def _canvas(img, header):
    s = min(620 / img.shape[0], 900 / img.shape[1], 2.4)
    disp = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    W = max(900, disp.shape[1] + 20)
    canvas = np.full((disp.shape[0] + 110, W, 3), 25, np.uint8)
    x0 = (W - disp.shape[1]) // 2
    canvas[110:110 + disp.shape[0], x0:x0 + disp.shape[1]] = disp
    for r, line in enumerate(header):
        cv2.putText(canvas, line, (12, 24 + 24 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def todo():
    """Observations without a hand direction (sorted by time)."""
    known = directions()
    obs = observations()
    return [(int(r.stimulus), r.animal) for r in obs.sort_values(["onset_time", "animal"]).itertuples()
            if (int(r.stimulus), r.animal) not in known]


def label(n=None, order="random", seed=1):
    """Score by hand every observation not scored yet. Saved after every answer; run again to continue."""
    crops = PC.load_crops()
    keys = [k for k in todo() if (k[0], k[1], T_ANALYSIS) in crops]
    if order == "random":
        np.random.default_rng(seed).shuffle(keys)
    keys = keys[:n] if n else keys
    rows = read_labels().to_dict("records")
    if not keys:
        print("Every observation is scored.")
        return
    win = "COIL DIRECTION"
    print(f"{len(keys)} observations to score. Saved after every answer; ESC to stop (run again to continue).")
    history, i = [], 0
    cv2.namedWindow(win)
    while i < len(keys):
        k = (*keys[i], T_ANALYSIS)
        img = PC.prepared(crops[k])
        header = [f"{PC.sid(k)}   {i + 1} / {len(keys)}",
                  "follow the body from the HEAD (centre) to the TAIL (outside): it turns ...",
                  "1/R clockwise   2/L counterclockwise   3 unclear   4 not coiled   SPACE skip   B back   ESC quit"]
        cv2.imshow(win, _canvas(img, header))
        key = cv2.waitKeyEx(0)
        if key < 0 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        c = key & 0xFF
        if c in (27, ord("q"), ord("Q")):
            break
        if c in (ord("b"), ord("B")):
            if history:
                i = history.pop()
                rows = [r for r in rows if r["sample_id"] != PC.sid((*keys[i], T_ANALYSIS))]
                pd.DataFrame(rows, columns=LABEL_COLS).to_csv(LABELS, index=False)
            continue
        if c == 32:
            i += 1
            continue
        lb = KEYS.get(c)
        if lb is None:
            continue
        rel = f"photos/{PC.sid(k)}.jpg"
        CC.imwrite_jpg(DIR / rel, img, PC.QUALITY)
        rows = [r for r in rows if r["sample_id"] != PC.sid(k)]
        rows.append(dict(sample_id=PC.sid(k), stimulus=k[0], animal=k[1], t_rel_s=k[2], label=lb,
                         labeled_at=CC.now(), image=rel))
        DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=LABEL_COLS).to_csv(LABELS, index=False)
        history.append(i)
        i += 1
    cv2.destroyAllWindows()
    print(f"{len(todo())} observations left to score.")


# ---------------------------------------------------------------- analysis over time

def table():
    """One row per stimulus x animal at T_ANALYSIS: state of states.csv + hand coil direction."""
    states = pd.read_csv(C.DIR_STATES / "states.csv")
    d = states[["stimulus", "animal", "onset_time", "phase", "before_clock_time", "before_state",
                "before_posture"]].copy()
    known = directions()
    lab = [known.get((int(r.stimulus), r.animal), NOT_SCORED) for r in d.itertuples()]
    still_coiled = d.before_state.isin(STILL_COILED).to_numpy()
    d["direction"] = np.where(still_coiled, lab, "")
    d.loc[d.direction == NOT_COILED, "direction"] = ""          # posture error: not a coiled observation
    d["t"] = pd.to_datetime(d.onset_time)
    return d.sort_values(["animal", "t"]).reset_index(drop=True)


def bouts(seq):
    """Runs of equal successive values -> list of the values of each run."""
    out = []
    for v in seq:
        if not out or out[-1] != v:
            out.append(v)
    return out


def stats(d):
    from scipy.stats import binomtest
    import step7_states as S7
    s = d[d.direction.isin([CW, CCW])].copy()
    s["cw"] = (s.direction == CW).astype(float)
    s["cycle"] = (s.t - pd.Timedelta(hours=hours(C.DAY[0]))).dt.date
    cyc = s.groupby(["animal", "cycle", "phase"]).cw.mean().unstack().reindex(columns=["day", "night"])
    cyc = cyc.dropna() * 100
    rows = []
    for a in sorted(s.animal.unique()) + ["all"]:
        g = s if a == "all" else s[s.animal == a]
        dd = d if a == "all" else d[d.animal == a]
        b = [v for an, gg in g.groupby("animal") for v in bouts(gg.sort_values("t").direction)]
        c = cyc if a == "all" else (cyc.loc[[a]] if a in cyc.index.get_level_values(0) else cyc.iloc[:0])
        diff = (c.night - c.day).to_numpy()
        nb_cw = sum(v == CW for v in b)
        rows.append(dict(animal=a, n_clockwise=int(g.cw.sum()), n_counterclockwise=int(len(g) - g.cw.sum()),
                         n_unclear=int((dd.direction == UNCLEAR).sum()),
                         n_not_scored=int((dd.direction == NOT_SCORED).sum()),
                         pct_clockwise=100 * g.cw.mean(), n_bouts=len(b), n_bouts_clockwise=nb_cw,
                         n_switches=len(b) - g.animal.nunique(),
                         p_preference_bouts=binomtest(nb_cw, len(b), 0.5).pvalue if b else np.nan,
                         pct_cw_day=100 * g[g.phase == "day"].cw.mean(),
                         pct_cw_night=100 * g[g.phase == "night"].cw.mean(),
                         n_cycles=len(diff), n_cycles_night_higher=int((diff > 0).sum()),
                         p_day_night=S7._sign_flip_p(diff)))
    return pd.DataFrame(rows)


def figures(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import step7_states as S7
    animals = sorted(d.animal.unique())
    # 1. direction at every stimulus over the recording
    fig, ax = plt.subplots(figsize=(15, 1.0 + 0.8 * len(animals)))
    t0, t1 = d.t.min().floor("D"), d.t.max().ceil("D")
    day = t0
    while day < t1:                                         # night bands
        a = day + pd.Timedelta(hours=hours(C.DAY[0]))
        b = day + pd.Timedelta(hours=hours(C.DAY[1]))
        ax.axvspan(day, a, color="0.15", alpha=0.08, lw=0)
        ax.axvspan(b, day + pd.Timedelta(days=1), color="0.15", alpha=0.08, lw=0)
        day += pd.Timedelta(days=1)
    marks = {CW: ">", CCW: "<", UNCLEAR: "o", NOT_SCORED: "x"}
    for i, a in enumerate(animals):
        g = d[d.animal == a]
        ax.scatter(g.t[g.direction == ""], np.full((g.direction == "").sum(), i), s=10, c="0.85", marker="|")
        for c in (CW, CCW, UNCLEAR, NOT_SCORED):
            gg = g[g.direction == c]
            if c == NOT_SCORED and gg.empty:
                continue
            ax.scatter(gg.t, np.full(len(gg), i), s=36, c=COLOURS[c], label=c if i == 0 else None,
                       marker=marks[c], linewidths=1.2 if c == NOT_SCORED else None,
                       edgecolors=None if c == NOT_SCORED else "none")
    ax.set_yticks(range(len(animals)), animals)
    ax.set_ylim(-0.7, len(animals) - 0.3)
    ax.set_xlim(d.t.min() - pd.Timedelta(hours=1), d.t.max() + pd.Timedelta(hours=1))
    loc = mdates.AutoDateLocator(minticks=6, maxticks=14)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False, fontsize=9)
    ax.set_title(f"Coil direction (scored by hand) at {T_ANALYSIS:g} s before each stimulus "
                 "(grey tick = not coiled or moving; grey band = night)", fontsize=10, pad=34)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(DIR / "coil_timeline.png", dpi=120)
    plt.close(fig)
    # 2. % clockwise by hour of the day
    s = d[d.direction.isin([CW, CCW])].copy()
    s["hbin"] = s.t.dt.hour
    groups = [("all animals", s)] + [(a, s[s.animal == a]) for a in animals]
    fig, axs = plt.subplots(len(groups), 1, figsize=(12, 1.8 * len(groups) + 1), sharex=True, squeeze=False)
    for ax, (name, g) in zip(axs[:, 0], groups):
        S7.shade_night(ax, -0.5, 23.5)
        pct = g.groupby("hbin").direction.apply(lambda v: 100 * (v == CW).mean()).reindex(range(24))
        n = g.groupby("hbin").size().reindex(range(24), fill_value=0)
        ax.bar(pct.index + 0.5, pct.fillna(0), 0.8, color=COLOURS[CW])
        ax.bar(pct.index + 0.5, (100 - pct).where(n > 0, 0), 0.8, bottom=pct.fillna(0), color=COLOURS[CCW])
        for h in range(24):
            ax.text(h + 0.5, 101, str(n[h]), ha="center", va="bottom", fontsize=6.5, color="0.4")
        ax.axhline(50, color="k", lw=0.6, ls=":")
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 50, 100])
        ax.set_ylabel(f"{name}\n% clockwise", fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axs[-1, 0].set_xlim(0, 24)
    axs[-1, 0].set_xticks(range(0, 25, 2))
    axs[-1, 0].set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)], fontsize=8)
    axs[-1, 0].set_xlabel("time of day (grey = night); number above a bar = coiled animals scored")
    fig.suptitle("Coil direction (scored by hand) by hour of the day: clockwise (orange) / "
                 "counterclockwise (blue)", fontsize=11)
    fig.tight_layout()
    fig.savefig(DIR / "coil_by_hour.png", dpi=120)
    plt.close(fig)


def analyse():
    d = table()
    left = int((d.direction == NOT_SCORED).sum())
    if left:
        print(f"{left} coiled observations not scored yet (label() to score them); shown as '{NOT_SCORED}'.")
    st = stats(d)
    DIR.mkdir(parents=True, exist_ok=True)
    save_csv(d.drop(columns="t"), DIR / "coil_direction.csv")
    save_csv(st, DIR / "coil_stats.csv", float_format="%.4f")
    figures(d)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(st.round(3).to_string(index=False))
    print(f"-> {DIR}: coil_direction.csv, coil_stats.csv, coil_timeline.png, coil_by_hour.png")
    return d, st


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["label", "analyse"])
    p.add_argument("--n", type=int, default=None, help="score at most n observations this time")
    p.add_argument("--order", choices=["random", "time"], default="random")
    a = p.parse_args()
    {"label": lambda: label(a.n, a.order), "analyse": analyse}[a.action]()
