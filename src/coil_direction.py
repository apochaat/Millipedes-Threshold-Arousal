"""Direction of coiling (clockwise / counterclockwise) of the coiled animals, and how it changes over time.

Definition (seen from above, as in the video): follow the body FROM THE HEAD (in the centre of the coil)
TO THE TAIL (outside); the body turns either clockwise or counterclockwise on the screen.
Only animals classified "curled" or "intermediate" by the posture classifier (posture_classifier.py)
are scored.

Method: same as the posture classifier (frozen ImageNet MobileNetV3-Small, mean over 4 rotations,
logistic regression), with one addition: a MIRRORED image has the OPPOSITE direction. So
  - every hand label gives a second training example for free (mirrored crop, opposite label);
  - at prediction, p(clockwise) = mean of p(clockwise | crop) and p(counterclockwise | mirrored crop):
    the result is exactly symmetric (no built-in preference for one direction);
  - cross-validation holds out all crops of a stimulus (and their mirrors) together.
A prediction with probability < THRESHOLD for both directions is "unclear".

Analysis over time (one observation per stimulus x animal: the posture at -1 s in states.csv, animal
still and curled / intermediate):
  - per animal: % clockwise. Successive stimuli of one animal are not independent (an animal often
    stays coiled the same way for hours), so the preference test counts BOUTS: runs of successive
    observations with the same direction; exact binomial test of the bouts' directions vs 50 %.
    n_switches = number of direction changes.
  - day vs night: % clockwise per day / night cycle, exact sign-flip test on the cycle differences
    (as step 7; with 4 cycles per animal the smallest possible p is 0.125).
  - figures: direction of each animal at every stimulus over the whole recording, and % clockwise by
    hour of the day.

    python src/coil_direction.py label [--n 100] [--uncertain]   # keys 1 clockwise, 2 counterclockwise
    python src/coil_direction.py train
    python src/coil_direction.py predict        # every curled / intermediate crop
    python src/coil_direction.py analyse        # tables and figures over time

Outputs (config.DIR_STATES / "coil_direction"): labels.csv, photos/, model/ (classifier, training
report, confusion matrix), predictions.csv (every crop), coil_direction.csv (one row per stimulus x
animal at -1 s), coil_stats.csv, coil_timeline.png, coil_by_hour.png, qc/.
"""
import argparse
import hashlib
import random

import cv2
import numpy as np
import pandas as pd

import config as C
import curl_classifier_claude as CC
import posture_classifier as PC
from common import hours, save_csv

DIR = C.DIR_STATES / "coil_direction"
LABELS = DIR / "labels.csv"
PRED = DIR / "predictions.csv"
MODEL = DIR / "model" / "classifier.joblib"
CW, CCW, UNCLEAR = "clockwise", "counterclockwise", "unclear"
OPPOSITE = {CW: CCW, CCW: CW}
THRESHOLD = 0.7
COILED = ("Curling", "Intermediate")       # posture classes scored for direction
T_ANALYSIS = -1.0                          # s, time point of the analysis (= "before" in states.csv)
LABEL_COLS = ["sample_id", "stimulus", "animal", "t_rel_s", "label", "labeled_at", "image"]
COLOURS = {CW: "#D9622B", CCW: "#1F6FB4", UNCLEAR: "#BBBBBB"}


def read_labels():
    return pd.read_csv(LABELS) if LABELS.exists() else pd.DataFrame(columns=LABEL_COLS)


def coiled_keys(crops):
    """Crops classified curled / intermediate by the posture classifier (not excluded)."""
    if not PC.PRED.exists():
        raise SystemExit("Run the posture classifier first (posture_classifier.py train + predict).")
    p = pd.read_csv(PC.PRED)
    p = p[p.label.isin(COILED)]
    keep = PC.keep_keys(crops)
    return [k for k in ((int(r.stimulus), r.animal, float(r.t_rel_s)) for r in p.itertuples())
            if k in crops and k in keep]


# ---------------------------------------------------------------- labelling window

def _canvas(img, header):
    disp = cv2.resize(img, None, fx=2.4, fy=2.4, interpolation=cv2.INTER_LINEAR)
    if disp.shape[0] > 620:
        s = 620 / disp.shape[0]
        disp = cv2.resize(disp, None, fx=s, fy=s)
    W = max(820, disp.shape[1] + 20)
    canvas = np.full((disp.shape[0] + 110, W, 3), 25, np.uint8)
    x0 = (W - disp.shape[1]) // 2
    canvas[110:110 + disp.shape[0], x0:x0 + disp.shape[1]] = disp
    for r, line in enumerate(header):
        cv2.putText(canvas, line, (12, 24 + 24 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def label(n=100, uncertain=False, seed=None):
    crops = PC.load_crops()
    lab = read_labels()
    done = set(lab.sample_id)
    keys = [k for k in coiled_keys(crops) if PC.sid(k) not in done]
    if uncertain:
        if not PRED.exists():
            raise SystemExit("--uncertain needs a model and its predictions: run train and predict first.")
        p = pd.read_csv(PRED).set_index("sample_id").p_clockwise
        keys = sorted(keys, key=lambda k: abs(p.get(PC.sid(k), 0.5) - 0.5))[:n]
    else:
        # one crop per stimulus x animal first (crops of one stimulus are near copies)
        rng = random.Random(seed)
        rng.shuffle(keys)
        seen, first, rest = set(), [], []
        for k in keys:
            (rest if (k[0], k[1]) in seen else first).append(k)
            seen.add((k[0], k[1]))
        keys = (first + rest)[:n]
    rows = lab.to_dict("records")
    win = "COIL DIRECTION | 1 clockwise   2 counterclockwise   3 unclear"
    print(f"{len(keys)} photos to label. Saved after every answer; ESC to stop.")
    history, i = [], 0
    cv2.namedWindow(win)
    while i < len(keys):
        k = keys[i]
        img = PC.prepared(crops[k])
        header = [f"{PC.sid(k)}   photo {i + 1} / {len(keys)}   ({len(rows)} labels)",
                  "follow the body from the HEAD (centre) to the TAIL (outside): it turns ...",
                  "1 / R = clockwise    2 / L = counterclockwise    3 = unclear    SPACE skip   B undo   ESC quit"]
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
                rows = [r for r in rows if r["sample_id"] != PC.sid(keys[i])]
                pd.DataFrame(rows, columns=LABEL_COLS).to_csv(LABELS, index=False)
            continue
        if c == 32:
            i += 1
            continue
        lb = {ord("1"): CW, ord("r"): CW, ord("R"): CW, ord("2"): CCW, ord("l"): CCW, ord("L"): CCW,
              ord("3"): UNCLEAR}.get(c)
        if lb is None:
            continue
        rel = f"photos/{PC.sid(k)}.jpg"
        CC.imwrite_jpg(DIR / rel, img, PC.QUALITY)
        rows.append(dict(sample_id=PC.sid(k), stimulus=k[0], animal=k[1], t_rel_s=k[2], label=lb,
                         labeled_at=CC.now(), image=rel))
        DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=LABEL_COLS).to_csv(LABELS, index=False)
        history.append(i)
        i += 1
    cv2.destroyAllWindows()
    lab = read_labels()
    print(lab.label.value_counts().to_string() if len(lab) else "no labels")


# ---------------------------------------------------------------- features, training, prediction

def features(keys, crops, enc):
    """Features of the crops and of their mirror images, cached by crop content."""
    f = DIR / "model" / "features.npz"
    cache = {}
    if f.exists():
        z = np.load(f, allow_pickle=False)
        if str(z["encoder"]) == enc.id:
            cache = dict(zip(z["keys"].tolist(), z["X"]))
    tag = {k: PC.sid(k) + "_" + hashlib.md5(crops[k].tobytes()).hexdigest()[:10] for k in keys}
    need = [(k, m) for k in keys for m in (0, 1) if f"{tag[k]}_{m}" not in cache]
    for i in range(0, len(need), 32):
        chunk = need[i:i + 32]
        imgs = [PC.prepared(cv2.flip(crops[k], 1) if m else crops[k]) for k, m in chunk]
        for (k, m), x in zip(chunk, enc(imgs)):
            cache[f"{tag[k]}_{m}"] = x
        print(f"\r  features {min(i + 32, len(need))}/{len(need)}", end="", flush=True)
    if need:
        print()
        f.parent.mkdir(parents=True, exist_ok=True)
        ks = list(cache)
        np.savez_compressed(f, keys=np.array(ks), X=np.stack([cache[k] for k in ks]), encoder=enc.id)
    return (np.stack([cache[f"{tag[k]}_0"] for k in keys]), np.stack([cache[f"{tag[k]}_1"] for k in keys]))


def _fit(X, Xm, y):
    """Training set = crops + mirrored crops with the opposite label."""
    return CC.make_classifier().fit(np.r_[X, Xm], np.r_[y, [OPPOSITE[v] for v in y]])


def _p_cw(model, X, Xm):
    """Symmetric probability of clockwise: mean of p(cw | crop) and p(ccw | mirrored crop)."""
    i = list(model.classes_).index(CW)
    return (model.predict_proba(X)[:, i] + 1 - model.predict_proba(Xm)[:, i]) / 2


def _decide(p):
    return np.where(p >= THRESHOLD, CW, np.where(p <= 1 - THRESHOLD, CCW, UNCLEAR))


def train(seed=42):
    import joblib
    from sklearn.model_selection import GroupKFold
    crops = PC.load_crops()
    lab = read_labels()
    lab = lab[lab.label.isin([CW, CCW])]
    lab = lab[[(int(r.stimulus), r.animal, float(r.t_rel_s)) in crops for r in lab.itertuples()]]
    keys = [(int(r.stimulus), r.animal, float(r.t_rel_s)) for r in lab.itertuples()]
    y = lab.label.to_numpy()
    print(f"Labels: {pd.Series(y).value_counts().to_dict()} (+ the same number of mirrored crops)")
    if len(y) < 10:
        raise SystemExit("Label at least 10 coiled animals first.")
    enc = CC.Encoder()
    X, Xm = features(keys, crops, enc)
    groups = lab.stimulus.to_numpy()
    k = int(min(5, len(set(groups))))
    p = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
        p[te] = _p_cw(_fit(X[tr], Xm[tr], y[tr]), X[te], Xm[te])
    pred = _decide(p)
    sure = pred != UNCLEAR
    acc_all = float((np.where(p >= 0.5, CW, CCW) == y).mean())
    acc_sure = float((pred[sure] == y[sure]).mean()) if sure.any() else np.nan
    cm = pd.crosstab(pd.Series(y, name="manual"), pd.Series(pred, name="predicted"))
    lines = [f"Training report  {CC.now()}", f"labelled coiled animals: {len(y)} {pd.Series(y).value_counts().to_dict()}"
             " (+ mirrored copies with the opposite label)", f"encoder: {enc.id}", "",
             f"Cross-validation ({k}-fold, all crops of a stimulus held out together):",
             f"  accuracy, every crop (p >= 0.5): {acc_all:.3f}",
             f"  accuracy of the crops kept (p >= {THRESHOLD} or <= {1 - THRESHOLD:.1f}): {acc_sure:.3f}, "
             f"kept {sure.mean():.0%}", "", cm.to_string()]
    final = _fit(X, Xm, y)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(classifier=final, encoder_id=enc.id, n_train=len(y), cv_accuracy=acc_all,
                     trained=CC.now()), MODEL)
    lab.assign(p_clockwise=p.round(3), predicted=pred).to_csv(DIR / "model" / "cv_predictions.csv", index=False)
    wrong = lab[(pred != y) & sure]
    CC.montage([CC.imread(DIR / i) for i in wrong.image[:64]],
               [f"{r.sample_id} M:{r.label[:5]}" for r in wrong.head(64).itertuples()],
               DIR / "qc" / "cv_errors.jpg", title=f"Cross-validation errors ({len(wrong)}), M = manual label")
    txt = "\n".join(lines)
    CC.atomic_write(DIR / "model" / "training_report.txt", txt)
    print("\n" + txt + f"\nModel -> {MODEL}")


def predict():
    import joblib
    if not MODEL.exists():
        raise SystemExit("No model: label and train first.")
    model = joblib.load(MODEL)
    crops = PC.load_crops()
    keys = sorted(coiled_keys(crops))
    enc = CC.Encoder()
    X, Xm = features(keys, crops, enc)
    p = _p_cw(model["classifier"], X, Xm)
    out = pd.DataFrame(dict(sample_id=[PC.sid(k) for k in keys], stimulus=[k[0] for k in keys],
                            animal=[k[1] for k in keys], t_rel_s=[k[2] for k in keys],
                            direction=_decide(p), p_clockwise=p.round(4)))
    DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PRED, index=False)
    rng = np.random.default_rng(0)
    for c in (CW, CCW, UNCLEAR):
        sel = out[out.direction == c]
        sel = sel.iloc[rng.permutation(len(sel))[:48]]
        CC.montage([PC.prepared(crops[(r.stimulus, r.animal, r.t_rel_s)]) for r in sel.itertuples()],
                   [f"{r.sample_id} {r.p_clockwise:.2f}" for r in sel.itertuples()],
                   DIR / "qc" / f"predictions_{c}.jpg", title=f"Predicted {c} ({len(sel)} random examples)")
    print(out.direction.value_counts().to_string() + f"\n-> {PRED}; examples in {DIR / 'qc'}")
    return out


# ---------------------------------------------------------------- analysis over time

def table():
    """One row per stimulus x animal at T_ANALYSIS: posture / state of states.csv + coil direction."""
    states = pd.read_csv(C.DIR_STATES / "states.csv")
    pred = pd.read_csv(PRED)
    pred = pred[pred.t_rel_s == T_ANALYSIS][["stimulus", "animal", "direction", "p_clockwise"]]
    d = states[["stimulus", "animal", "onset_time", "phase", "before_clock_time", "before_state",
                "before_posture"]].merge(pred, on=["stimulus", "animal"], how="left")
    still_coiled = d.before_state.isin(["curled", "intermediate"])
    d["direction"] = np.where(still_coiled, d.direction.fillna(UNCLEAR), "")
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
        b = [v for an, gg in g.groupby("animal") for v in bouts(gg.sort_values("t").direction)]
        c = cyc if a == "all" else (cyc.loc[[a]] if a in cyc.index.get_level_values(0) else cyc.iloc[:0])
        diff = (c.night - c.day).to_numpy()
        nb_cw = sum(v == CW for v in b)
        rows.append(dict(animal=a, n_coiled=len(g), n_unclear=int((d.direction == UNCLEAR)[
                             (d.animal == a) if a != "all" else slice(None)].sum()),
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
    for i, a in enumerate(animals):
        g = d[d.animal == a]
        ax.scatter(g.t[g.direction == ""], np.full((g.direction == "").sum(), i), s=10, c="0.85", marker="|")
        for c in (CW, CCW, UNCLEAR):
            gg = g[g.direction == c]
            ax.scatter(gg.t, np.full(len(gg), i), s=36, c=COLOURS[c], label=c if i == 0 else None,
                       marker=">" if c == CW else "<" if c == CCW else "o", edgecolors="none")
    ax.set_yticks(range(len(animals)), animals)
    ax.set_ylim(-0.7, len(animals) - 0.3)
    ax.set_xlim(d.t.min() - pd.Timedelta(hours=1), d.t.max() + pd.Timedelta(hours=1))
    loc = mdates.AutoDateLocator(minticks=6, maxticks=14)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False, fontsize=9)
    ax.set_title(f"Coil direction at {T_ANALYSIS:g} s before each stimulus (grey tick = not coiled or moving; "
                 "grey band = night)", fontsize=10, pad=28)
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
    fig.suptitle("Coil direction by hour of the day: clockwise (orange) / counterclockwise (blue)", fontsize=11)
    fig.tight_layout()
    fig.savefig(DIR / "coil_by_hour.png", dpi=120)
    plt.close(fig)


def analyse():
    if not PRED.exists():
        raise SystemExit("No predictions: run predict first.")
    d = table()
    st = stats(d)
    save_csv(d.drop(columns="t"), DIR / "coil_direction.csv")
    save_csv(st, DIR / "coil_stats.csv", float_format="%.4f")
    figures(d)
    pd.set_option("display.width", 200)
    print(st.round(3).to_string(index=False))
    print(f"-> {DIR}: coil_direction.csv, coil_stats.csv, coil_timeline.png, coil_by_hour.png")
    return d, st


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["label", "train", "predict", "analyse"])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--uncertain", action="store_true")
    a = p.parse_args()
    {"label": lambda: label(a.n, a.uncertain), "train": train, "predict": predict, "analyse": analyse}[a.action]()
