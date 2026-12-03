#!/usr/bin/env python3
"""
coil_direction_claude.py - direction of coiling (clockwise / counterclockwise) of millipedes in long
top-view videos, over time. Extension of curl_classifier_claude.py: it uses the SAME project folder
(chambers, videos, posture predictions) and needs no stimulus.

Definition (seen from above, as in the video): follow the body FROM THE HEAD (centre of the coil) TO
THE TAIL (outside); it turns clockwise or counterclockwise on the screen. Only the intervals that the
posture classifier scored "Curling" or "Intermediate" are scored for direction.

Method in one paragraph
    Same image description as curl_classifier_claude (frozen ImageNet MobileNetV3-Small, mean over 4
    rotations) and a logistic regression, with one addition: a MIRRORED image has the OPPOSITE
    direction. Every hand label therefore also gives a mirrored training example with the opposite
    label, and the prediction averages p(clockwise | image) and p(counterclockwise | mirrored image),
    which makes it exactly symmetric (no built-in preference for one direction). Accuracy is estimated
    by cross-validation holding out whole 10-min blocks. p between 1-THRESHOLD and THRESHOLD = unclear.

Over time
    coiling EPISODE = consecutive coiled intervals (Curling / Intermediate) of one animal, without a
    gap. Its direction = the majority of its scored intervals. Each episode is one "decision" of the
    animal, so the preference test counts episodes, not intervals (intervals of one episode are not
    independent): exact binomial test of the clockwise episodes vs 50 %. Also: % clockwise time per
    animal, per video, per hour, day vs night (--day), direction changes WITHIN an episode.

Workflow (after curl_classifier_claude.py setup / sample / label / train / predict on the videos)
    python coil_direction_claude.py --project P label   [--n 100] [--uncertain]
    python coil_direction_claude.py --project P train
    python coil_direction_claude.py --project P predict [--video "F:/x/*.avi"]   (default: every scored video)
    python coil_direction_claude.py --project P report  [--day 06:45-18:45]

The photos to label are the project's training photos that were labelled Curling / Intermediate
(label more postures first if there are too few). Keys: 1 clockwise, 2 counterclockwise, 3 unclear,
SPACE skip, B undo, ESC stop (saved after every answer).

Outputs in <project>/coil/: labels.csv, model/ (classifier, training_report.txt, cv_errors.jpg),
predictions/<animal>_direction.csv (every coiled interval), <animal>_episodes.csv, summary.csv,
hourly.csv, day_night.csv, plots/coil_timeline.png, plots/coil_by_hour.png, qc/.
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import curl_classifier_claude as CC  # noqa: E402

CW, CCW, UNCLEAR = "clockwise", "counterclockwise", "unclear"
OPPOSITE = {CW: CCW, CCW: CW}
COILED = ("Curling", "Intermediate")
THRESHOLD = 0.7
COLORS = {CW: "#D9622B", CCW: "#1F6FB4", UNCLEAR: "#BBBBBB"}
LABEL_FIELDS = ["sample_id", "id", "video_key", "time_s", "datetime", "label", "labeled_at", "image"]


class Coil:
    def __init__(self, prj):
        self.prj = prj
        self.dir = prj.dir / "coil"

    labels_csv = property(lambda s: s.dir / "labels.csv")
    model_f = property(lambda s: s.dir / "model" / "classifier.joblib")
    parts = property(lambda s: s.dir / "predictions" / "_parts")

    def labels(self):
        return CC.read_csv(self.labels_csv)

    def save(self, rows):
        CC.write_csv(self.labels_csv, rows, LABEL_FIELDS)


# =========================================================================================
# label
# =========================================================================================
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


def cmd_label(prj, a):
    co = Coil(prj)
    rows = co.labels()
    done = {r["sample_id"] for r in rows}
    cand = [r for r in prj.labels() if r["label"] in COILED and r["sample_id"] not in done]
    if not cand:
        sys.exit("No photo labelled Curling / Intermediate left: label postures first "
                 "(curl_classifier_claude.py label).")
    if a.uncertain:
        if not co.model_f.exists():
            sys.exit("--uncertain needs a trained model (train first).")
        p = _pool_probabilities(prj, co, cand)
        cand = sorted(cand, key=lambda r: abs(p[r["sample_id"]] - 0.5))
    else:
        random.Random(a.seed).shuffle(cand)
    todo = cand[:a.n]
    win = "COIL DIRECTION | 1 clockwise   2 counterclockwise   3 unclear"
    print(f"{len(todo)} photos to label ({len(cand)} coiled photos not labelled yet). ESC to stop.")
    hist, i = [], 0
    cv2.namedWindow(win)
    while i < len(todo):
        r = todo[i]
        img = CC.imread(prj.dir / r["image"])
        header = [f"{r['id']}  |  {r['datetime']}  |  photo {i + 1} / {len(todo)}  ({len(rows)} labels)",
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
            if hist:
                i = hist.pop()
                rows = [x for x in rows if x["sample_id"] != todo[i]["sample_id"]]
                co.save(rows)
            continue
        if c == 32:
            i += 1
            continue
        lb = {ord("1"): CW, ord("r"): CW, ord("R"): CW, ord("2"): CCW, ord("l"): CCW, ord("L"): CCW,
              ord("3"): UNCLEAR}.get(c)
        if lb is None:
            continue
        rows.append(dict(sample_id=r["sample_id"], id=r["id"], video_key=r["video_key"], time_s=r["time_s"],
                         datetime=r["datetime"], label=lb, labeled_at=CC.now(), image=r["image"]))
        co.save(rows)
        hist.append(i)
        i += 1
    cv2.destroyAllWindows()
    print(pd.Series([r["label"] for r in co.labels()]).value_counts().to_string())


# =========================================================================================
# features, model
# =========================================================================================
def feats(enc, images, batch=32):
    """Features of the images and of their mirror images."""
    X, Xm = [], []
    for i in range(0, len(images), batch):
        ch = images[i:i + batch]
        X.append(enc(ch))
        Xm.append(enc([cv2.flip(im, 1) for im in ch]))
    return np.concatenate(X), np.concatenate(Xm)


def fit(X, Xm, y):
    return CC.make_classifier().fit(np.r_[X, Xm], np.r_[y, [OPPOSITE[v] for v in y]])


def p_cw(clf, X, Xm):
    i = list(clf.classes_).index(CW)
    return (clf.predict_proba(X)[:, i] + 1 - clf.predict_proba(Xm)[:, i]) / 2


def decide(p, th=THRESHOLD):
    return np.where(p >= th, CW, np.where(p <= 1 - th, CCW, UNCLEAR))


def _pool_probabilities(prj, co, rows):
    import joblib
    m = joblib.load(co.model_f)
    enc = CC.Encoder()
    X, Xm = feats(enc, [CC.imread(prj.dir / r["image"]) for r in rows])
    return dict(zip([r["sample_id"] for r in rows], p_cw(m["classifier"], X, Xm)))


def cmd_train(prj, a):
    import joblib
    from sklearn.model_selection import GroupKFold
    co = Coil(prj)
    rows = [r for r in co.labels() if r["label"] in (CW, CCW)]
    y = np.array([r["label"] for r in rows])
    print(f"Labels: {pd.Series(y).value_counts().to_dict()} (+ as many mirrored photos, opposite label)")
    if len(y) < 10 or len(set(y)) < 1:
        sys.exit("Label at least 10 coiled photos first.")
    enc = CC.Encoder(a.device)
    X, Xm = feats(enc, [CC.imread(prj.dir / r["image"]) for r in rows])
    block = prj.s("cv_block_s")
    groups = np.array([f"{r['video_key']}_{int(float(r['time_s']) // block)}" for r in rows])
    k = int(min(5, len(set(groups))))
    p = np.full(len(y), np.nan)
    if k >= 2:
        for tr, te in GroupKFold(n_splits=k).split(X, y, groups):
            p[te] = p_cw(fit(X[tr], Xm[tr], y[tr]), X[te], Xm[te])
    pred = decide(p)
    sure = pred != UNCLEAR
    head = [f"Coil direction training report  {CC.now()}", f"labelled photos: {len(y)} "
            f"{pd.Series(y).value_counts().to_dict()} (+ mirrored copies, opposite label)", f"encoder: {enc.id}", ""]
    if k >= 2:
        acc = float((np.where(p >= 0.5, CW, CCW) == y).mean())
        acc_sure = float((pred[sure] == y[sure]).mean()) if sure.any() else float("nan")
        lines = head + [
            f"Cross-validation ({k}-fold, held-out {block / 60:g}-min blocks):",
            f"  accuracy, every photo (p >= 0.5): {acc:.3f}",
            f"  accuracy of the photos kept (p >= {THRESHOLD} or <= {1 - THRESHOLD:.1f}): {acc_sure:.3f}, "
            f"kept {sure.mean():.0%}",
            "  -> if the accuracy is not well above 0.5, the image description does not capture the direction:",
            "     do not use the predictions.", "",
            pd.crosstab(pd.Series(y, name="manual"), pd.Series(pred, name="predicted")).to_string()]
    else:
        acc = None
        lines = head + [f"Cross-validation not possible: the labels come from a single {block / 60:g}-min block.",
                        "Label photos from more of the recording (sample more videos / hours)."]
    clf = fit(X, Xm, y)
    co.model_f.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(classifier=clf, encoder_id=enc.id, n_train=len(y), cv_accuracy=acc, trained=CC.now(),
                     animals=prj.cfg["animals"]), co.model_f)
    wrong = [j for j in range(len(y)) if sure[j] and pred[j] != y[j]]
    CC.montage([CC.imread(prj.dir / rows[j]["image"]) for j in wrong[:64]],
               [f"{rows[j]['id']} M:{y[j][:5]}" for j in wrong[:64]], co.dir / "qc" / "cv_errors.jpg",
               title=f"Cross-validation errors ({len(wrong)}), M = manual label")
    txt = "\n".join(lines)
    CC.atomic_write(co.dir / "model" / "training_report.txt", txt)
    print("\n" + txt + f"\nModel saved: {co.model_f}")


# =========================================================================================
# predict
# =========================================================================================
def cmd_predict(prj, a):
    import joblib
    co = Coil(prj)
    if not co.model_f.exists():
        sys.exit("No direction model: label and train first.")
    m = joblib.load(co.model_f)
    if m["animals"] != prj.cfg["animals"]:
        sys.exit("The direction model was trained with other chambers: train again.")
    vids = prj.videos()
    keys = [CC.video_key(v) for v in CC.expand_videos(a.video)] if a.video else \
        [p.stem for p in sorted(prj.parts_dir.glob("*.csv"))]
    enc = CC.Encoder(a.device)
    animals = {an["id"]: an for an in prj.cfg["animals"]}
    side, q = prj.s("image_max_side"), prj.s("jpeg_quality")
    for key in keys:
        part = prj.parts_dir / f"{key}.csv"
        out = co.parts / f"{key}.csv"
        if not part.exists():
            print(f"{key}: no posture predictions (run curl_classifier_claude.py predict first) - skipped")
            continue
        if out.exists() and not a.overwrite and out.stat().st_mtime > part.stat().st_mtime \
                and out.stat().st_mtime > co.model_f.stat().st_mtime:
            print(f"{key}: already scored (use --overwrite to rescore)")
            continue
        vr = vids.get(key)
        if vr is None or not Path(vr["video_path"]).exists():
            print(f"{key}: video not found - skipped")
            continue
        post = pd.read_csv(part, dtype=str, keep_default_na=False)
        post = post[post["label"].isin(COILED)]
        print(f"\n{vr['video_name']}: {len(post)} coiled animal x intervals to score")
        need = {}
        for r in post.itertuples():
            need.setdefault(int(r.frame), []).append(r)
        rows, imgs = [], []
        for f, frame in CC.read_frames(vr["video_path"], need.keys(), "direction"):
            for r in need[f]:
                if frame is None:
                    continue
                an = animals[r.id]
                imgs.append(CC.reduce_crop(frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]], side, q))
                rows.append(dict(id=r.id, video_name=r.video_name, video_key=key, interval=r.interval,
                                 frame=f, start_datetime=r.start_datetime, end_datetime=r.end_datetime,
                                 sample_datetime=r.sample_datetime, posture=r.label))
            if len(imgs) >= 256:
                _flush(m, enc, rows, imgs, out)
        _flush(m, enc, rows, imgs, out)
    cmd_report(prj, a)


_written = set()


def _flush(m, enc, rows, imgs, out):
    if not rows:
        return
    X, Xm = feats(enc, imgs)
    p = p_cw(m["classifier"], X, Xm)
    for r, v, d in zip(rows, p, decide(p)):
        r["p_clockwise"], r["direction"] = round(float(v), 4), d
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    first = out not in _written
    df.to_csv(out, mode="w" if first else "a", header=first, index=False)
    _written.add(out)
    rows.clear()
    imgs.clear()


# =========================================================================================
# report
# =========================================================================================
def episodes(g, interval):
    """Coiling episodes of one animal: consecutive coiled intervals without a gap, from the posture
    predictions (g = all intervals of the animal, sorted) joined with the directions."""
    t0 = pd.to_datetime(g["start_datetime"])
    t1 = pd.to_datetime(g["end_datetime"])
    coiled = g["label"].isin(COILED).to_numpy()
    gap = np.r_[True, (t0.to_numpy()[1:] - t1.to_numpy()[:-1]) / np.timedelta64(1, "s") > 1.5 * interval]
    out, i, n = [], 0, len(g)
    while i < n:
        if not coiled[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and coiled[j + 1] and not gap[j + 1]:
            j += 1
        d = g["direction"].iloc[i:j + 1]
        ncw, nccw = int((d == CW).sum()), int((d == CCW).sum())
        out.append(dict(id=g["id"].iloc[i], start=t0.iloc[i], end=t1.iloc[j],
                        duration_min=round((t1.iloc[j] - t0.iloc[i]).total_seconds() / 60, 2),
                        n_intervals=j - i + 1, n_clockwise=ncw, n_counterclockwise=nccw,
                        n_unclear=j - i + 1 - ncw - nccw,
                        direction=CW if ncw > nccw else CCW if nccw > ncw else UNCLEAR,
                        changes_inside=int(((d[d.isin([CW, CCW])] != d[d.isin([CW, CCW])].shift())
                                            .iloc[1:]).sum()) if (ncw + nccw) > 1 else 0,
                        video_name=g["video_name"].iloc[i]))
        i = j + 1
    return pd.DataFrame(out)


def is_day(t, day):
    a, b = [int(x[:2]) * 60 + int(x[3:5]) for x in day.split("-")]
    m = t.dt.hour * 60 + t.dt.minute
    return (m >= a) & (m < b)


def cmd_report(prj, a=None):
    from scipy.stats import binomtest
    co = Coil(prj)
    parts = sorted(co.parts.glob("*.csv"))
    if not parts:
        print("No direction predictions yet.")
        return
    dirs = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    post = pd.concat([pd.read_csv(prj.parts_dir / p.name, dtype=str, keep_default_na=False) for p in parts
                      if (prj.parts_dir / p.name).exists()], ignore_index=True)
    post = post[post["label"] != ""]
    post["interval"] = post["interval"].astype(int)
    full = post.merge(dirs[["id", "video_key", "interval", "p_clockwise", "direction"]],
                      on=["id", "video_key", "interval"], how="left")
    full["direction"] = full["direction"].where(full["label"].isin(COILED), "")
    full["direction"] = full["direction"].fillna(UNCLEAR)
    full["_t"] = pd.to_datetime(full["start_datetime"])
    full["dur"] = (pd.to_datetime(full["end_datetime"]) - full["_t"]).dt.total_seconds()
    full = full.sort_values(["id", "_t"]).reset_index(drop=True)
    interval = prj.s("interval_s")
    day = getattr(a, "day", None) or "06:45-18:45"
    out = co.dir / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    summ, eps_all = [], []
    for aid, g in full.groupby("id", sort=False):
        g[g["direction"] != ""][["id", "video_name", "interval", "start_datetime", "end_datetime", "label",
                                 "direction", "p_clockwise"]].to_csv(out / f"{aid}_direction.csv", index=False)
        ep = episodes(g, interval)
        ep.to_csv(out / f"{aid}_episodes.csv", index=False)
        eps_all.append(ep)
        for vname, gv in list(g.groupby("video_name", sort=False)) + [("ALL", g)]:
            c = gv[gv["direction"].isin([CW, CCW])]
            e = ep if vname == "ALL" else ep[ep["video_name"] == vname]
            e2 = e[e["direction"].isin([CW, CCW])]
            ncw = int((e2["direction"] == CW).sum())
            summ.append(dict(id=aid, video_name=vname, coiled_h=round(gv.loc[gv["direction"] != "", "dur"].sum() / 3600, 3),
                             pct_time_clockwise=round(100 * c.loc[c["direction"] == CW, "dur"].sum() / c["dur"].sum(), 1)
                             if len(c) else np.nan,
                             pct_unclear=round(100 * (gv["direction"] == UNCLEAR).sum() / max(1, (gv["direction"] != "").sum()), 1),
                             n_episodes=len(e), n_episodes_clockwise=ncw, n_episodes_counterclockwise=len(e2) - ncw,
                             p_preference_episodes=round(binomtest(ncw, len(e2), 0.5).pvalue, 4) if len(e2) else np.nan,
                             n_episodes_with_change=int((e["changes_inside"] > 0).sum()) if len(e) else 0))
    summ = pd.DataFrame(summ)
    summ.to_csv(co.dir / "summary.csv", index=False)
    c = full[full["direction"].isin([CW, CCW])].copy()
    c["hour"] = c["_t"].dt.floor("h")
    c["cw_s"] = c["dur"] * (c["direction"] == CW)
    hourly = c.groupby(["id", "hour"]).agg(coiled_min=("dur", lambda v: round(v.sum() / 60, 1)),
                                           cw_s=("cw_s", "sum"), tot=("dur", "sum")).reset_index()
    hourly["pct_clockwise"] = (100 * hourly.cw_s / hourly.tot).round(1)
    hourly.drop(columns=["cw_s", "tot"]).to_csv(co.dir / "hourly.csv", index=False)
    c["phase"] = np.where(is_day(c["_t"], day), "day", "night")
    dn = c.groupby(["id", "phase"]).apply(lambda v: pd.Series(dict(
        coiled_h=round(v.dur.sum() / 3600, 2), pct_time_clockwise=round(100 * v.cw_s.sum() / v.dur.sum(), 1))),
        include_groups=False).reset_index()
    dn.to_csv(co.dir / "day_night.csv", index=False)
    plots(prj, co, full, hourly, day)
    pd.set_option("display.width", 200)
    print("\n" + summ[summ.video_name == "ALL"].to_string(index=False))
    print(f"\nDay ({day}) vs night, % of coiled time clockwise:\n" + dn.to_string(index=False))
    print(f"\nResults in {co.dir}: summary.csv, hourly.csv, day_night.csv, predictions/, plots/")


def plots(prj, co, full, hourly, day):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    d = co.dir / "plots"
    d.mkdir(parents=True, exist_ok=True)
    ids = [i for i in prj.ids if i in set(full["id"])]
    a0, a1 = day.split("-")

    def nights(ax, t0, t1):
        x = t0.floor("D") - pd.Timedelta(days=1)
        while x < t1:
            s, e = x + pd.Timedelta(a0 + ":00"), x + pd.Timedelta(a1 + ":00")
            ax.axvspan(e, s + pd.Timedelta(days=1), color="0.15", alpha=0.08, lw=0)
            x += pd.Timedelta(days=1)

    fig, axs = plt.subplots(len(ids), 1, figsize=(15, 1.2 * len(ids) + 1.2), squeeze=False, sharex=True)
    t0, t1 = full["_t"].min(), pd.to_datetime(full["end_datetime"]).max()
    for ax, aid in zip(axs[:, 0], ids):
        g = full[full["id"] == aid]
        x0 = mdates.date2num(g["_t"].dt.to_pydatetime())
        w = g["dur"].to_numpy() / 86400
        for lab, col in [("", "#EEEEEE"), (UNCLEAR, COLORS[UNCLEAR]), (CW, COLORS[CW]), (CCW, COLORS[CCW])]:
            m = (g["direction"] == lab).to_numpy()
            if m.any():
                ax.broken_barh(list(zip(x0[m], w[m])), (0, 1), facecolors=col, lw=0)
        nights(ax, t0, t1)
        ax.set_xlim(t0, t1)
        ax.set_yticks([])
        ax.set_ylabel(aid, rotation=0, ha="right", va="center")
    loc = mdates.AutoDateLocator(minticks=4, maxticks=12)
    axs[-1, 0].xaxis.set_major_locator(loc)
    axs[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.legend(handles=[Patch(color=COLORS[CW], label="coiled clockwise"),
                        Patch(color=COLORS[CCW], label="coiled counterclockwise"),
                        Patch(color=COLORS[UNCLEAR], label="coiled, unclear"),
                        Patch(color="#EEEEEE", label="not coiled")], ncol=4, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(d / "coil_timeline.png", dpi=130)
    plt.close(fig)

    h = hourly.copy()
    h["hod"] = pd.to_datetime(h["hour"]).dt.hour
    fig, axs = plt.subplots(len(ids) + 1, 1, figsize=(12, 1.8 * (len(ids) + 1) + 1), sharex=True, squeeze=False)
    for ax, aid in zip(axs[:, 0], ["all animals"] + ids):
        g = h if aid == "all animals" else h[h["id"] == aid]
        cw = (g.pct_clockwise * g.coiled_min).groupby(g.hod).sum()
        tot = g.coiled_min.groupby(g.hod).sum()
        pct = (cw / tot).reindex(range(24))
        a, b = [int(x[:2]) + int(x[3:5]) / 60 for x in (a0, a1)]
        ax.axvspan(0, a, color="0.15", alpha=0.08, lw=0)
        ax.axvspan(b, 24, color="0.15", alpha=0.08, lw=0)
        ax.bar(pct.index + 0.5, pct.fillna(0), 0.8, color=COLORS[CW])
        ax.bar(pct.index + 0.5, (100 - pct).fillna(0), 0.8, bottom=pct.fillna(0), color=COLORS[CCW])
        ax.axhline(50, color="k", lw=0.6, ls=":")
        ax.set_ylim(0, 100)
        ax.set_ylabel(f"{aid}\n% clockwise", fontsize=9)
    axs[-1, 0].set_xlim(0, 24)
    axs[-1, 0].set_xticks(range(0, 25, 2))
    axs[-1, 0].set_xlabel("hour of the day (grey = night); % of the coiled time, clockwise (orange) / "
                          "counterclockwise (blue)")
    fig.tight_layout()
    fig.savefig(d / "coil_by_hour.png", dpi=130)
    plt.close(fig)


# =========================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=str(CC.DEFAULT_PROJECT), help="curl_classifier_claude project folder")
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("label")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--uncertain", action="store_true")
    s.add_argument("--seed", type=int, default=1)
    s = sp.add_parser("train")
    s.add_argument("--device", default="auto")
    s = sp.add_parser("predict")
    s.add_argument("--video", nargs="+")
    s.add_argument("--device", default="auto")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--day", default="06:45-18:45", help="lights on, HH:MM-HH:MM")
    s = sp.add_parser("report")
    s.add_argument("--day", default="06:45-18:45", help="lights on, HH:MM-HH:MM")
    a = p.parse_args()
    prj = CC.Project(a.project).require()
    print(f"=== coil_direction_claude | {a.cmd} | project: {prj.dir}")
    {"label": cmd_label, "train": cmd_train, "predict": cmd_predict, "report": cmd_report}[a.cmd](prj, a)


if __name__ == "__main__":
    main()
