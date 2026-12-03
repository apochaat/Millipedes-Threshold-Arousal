#!/usr/bin/env python3
"""
coil_direction_claude.py - direction of coiling (clockwise / counterclockwise) of millipedes in long
top-view videos, SCORED BY HAND every 10 min, and the time spent coiled in each direction by day and
by night, for curled and intermediate animals together and separately.
Extension of curl_classifier_claude.py: it uses the SAME project folder (chambers, videos, posture
predictions) and needs no stimulus.

Definition (seen from above, as in the video): follow the body FROM THE HEAD (centre of the coil) TO
THE TAIL (outside); it turns clockwise or counterclockwise on the screen.

Method
    1. A regular grid of time points every --every minutes (default 10, aligned on the clock: :00,
       :10, :20 ...). At each point, the posture of each animal comes from curl_classifier_claude
       (the 10-s interval that contains the point).
    2. Points where the animal is Curling or Intermediate are shown to you (photo of the chamber, full
       resolution), in random order (animals, days and nights mixed). You give the direction; the
       posture predicted by the model is shown and you can correct it (C / I) before answering.
    3. Each point stands for --every minutes: time in a direction = number of points x every.

Results (all for: curled + intermediate together, curled only, intermediate only)
    per animal and all animals, by day and by night (--day = lights-on hours): hours and % of the
    recorded time (animal present) spent coiled clockwise / counterclockwise / unclear, and % clockwise
    of the coiled time.
    BOUT = run of consecutive coiled points of one animal with the same direction (a point not coiled
    or a gap ends it). Successive points are not independent, so tests count bouts: preference = exact
    binomial test of the clockwise bouts vs 50 %; day vs night = Fisher exact test on the bouts starting
    by day vs by night. Bouts are computed for curled + intermediate (an animal can go from curled to
    intermediate inside one bout).

Workflow (after curl_classifier_claude.py setup / sample / label / train / predict on the videos)
    python coil_direction_claude.py --project P score   [--order time]   (resumable)
    python coil_direction_claude.py --project P report  [--day 06:45-18:45]
    (grid spacing: --every N before the command, e.g. --project P --every 5 score; default 10 min)

Keys while scoring: 1 or R = clockwise, 2 or L = counterclockwise, 3 = unclear,
4 = not coiled (posture error / no animal); C = posture is curled, I = posture is intermediate (before
the direction key; the model's posture is used otherwise); SPACE skip, B back, ESC stop.
Saved after every answer; run 'score' again to continue. 'score' ends with the report.

Outputs in <project>/coil/: points.csv (grid points), scores.csv (your answers), photos/,
results.csv (one row per grid point and animal), bouts.csv, day_night.csv, summary.csv, hourly.csv,
plots/coil_day_night.png, plots/coil_timeline.png, plots/coil_by_hour.png.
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

CW, CCW, UNCLEAR, NOT_COILED, NOT_SCORED = "clockwise", "counterclockwise", "unclear", "not coiled", "not scored"
CURLED, INTER = "Curling", "Intermediate"
COILED = (CURLED, INTER)
GROUPS = [("curled + intermediate", COILED), ("curled", (CURLED,)), ("intermediate", (INTER,))]
COLORS = {CW: "#D9622B", CCW: "#1F6FB4", UNCLEAR: "#BBBBBB", NOT_SCORED: "#E3C84F"}
PT_FIELDS = ["point_id", "id", "video_key", "video_name", "interval", "frame", "datetime", "posture_model", "image"]
SCORE_FIELDS = ["point_id", "direction", "posture", "scored_at"]
DIR_KEYS = {ord("1"): CW, ord("r"): CW, ord("R"): CW, ord("2"): CCW, ord("l"): CCW, ord("L"): CCW,
            ord("3"): UNCLEAR, ord("4"): NOT_COILED}


class Coil:
    def __init__(self, prj):
        self.prj = prj
        self.dir = prj.dir / "coil"

    points_csv = property(lambda s: s.dir / "points.csv")
    scores_csv = property(lambda s: s.dir / "scores.csv")

    def points(self):
        return CC.read_csv(self.points_csv)

    def scores(self):
        return {r["point_id"]: r for r in CC.read_csv(self.scores_csv)}

    def save_scores(self, sc):
        CC.write_csv(self.scores_csv, list(sc.values()), SCORE_FIELDS)


# =========================================================================================
# grid of points
# =========================================================================================
def postures(prj):
    parts = sorted(prj.parts_dir.glob("*.csv"))
    if not parts:
        sys.exit("No posture predictions: run curl_classifier_claude.py predict on the videos first.")
    p = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in parts], ignore_index=True)
    p = p[p["label"] != ""].copy()
    p["interval"] = p["interval"].astype(int)
    p["tstart"] = pd.to_datetime(p["start_datetime"])
    return p.sort_values(["id", "tstart"]).reset_index(drop=True)


def grid(prj, every_min):
    """One posture interval per animal and grid slot of every_min (the first interval of the slot)."""
    p = postures(prj)
    p["slot"] = p["tstart"].dt.floor(f"{every_min:g}min")
    return p.drop_duplicates(["id", "slot"]).reset_index(drop=True)


def make_points(prj, co, every_min):
    g = grid(prj, every_min)
    g = g[g["label"].isin(COILED)]
    rows = {r["point_id"]: r for r in co.points()}
    for r in g.itertuples():
        pid = f"{r.video_key}_{r.id}_{r.interval}"
        if pid not in rows:
            rows[pid] = dict(point_id=pid, id=r.id, video_key=r.video_key, video_name=r.video_name,
                             interval=r.interval, frame=r.frame, datetime=r.start_datetime,
                             posture_model=r.label, image=f"photos/{CC.safe_name(pid)}.jpg")
    CC.write_csv(co.points_csv, list(rows.values()), PT_FIELDS)
    return list(rows.values())


def extract_photos(prj, co, pts):
    """Full-resolution chamber photo of every point (one pass per video, only missing photos)."""
    animals = {an["id"]: an for an in prj.cfg["animals"]}
    vids = prj.videos()
    todo = {}
    for r in pts:
        if not (co.dir / r["image"]).exists():
            todo.setdefault(r["video_key"], {}).setdefault(int(r["frame"]), []).append(r)
    for key, need in todo.items():
        vr = vids.get(key)
        if vr is None or not Path(vr["video_path"]).exists():
            print(f"{key}: video not found - its points cannot be shown")
            continue
        print(f"\n{vr['video_name']}: extracting {sum(map(len, need.values()))} photos")
        for f, frame in CC.read_frames(vr["video_path"], need.keys(), "photos"):
            if frame is None:
                continue
            for r in need[f]:
                an = animals[r["id"]]
                CC.imwrite_jpg(co.dir / r["image"], frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]], 90)


# =========================================================================================
# score
# =========================================================================================
def _canvas(img, header):
    s = min(640 / img.shape[0], 900 / img.shape[1], 3.0)
    disp = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    W = max(900, disp.shape[1] + 20)
    canvas = np.full((disp.shape[0] + 134, W, 3), 25, np.uint8)
    x0 = (W - disp.shape[1]) // 2
    canvas[134:134 + disp.shape[0], x0:x0 + disp.shape[1]] = disp
    for r, (line, col) in enumerate(header):
        cv2.putText(canvas, line, (12, 24 + 26 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    return canvas


def cmd_score(prj, a):
    co = Coil(prj)
    pts = make_points(prj, co, a.every)
    extract_photos(prj, co, pts)
    sc = co.scores()
    todo = [r for r in pts if r["point_id"] not in sc and (co.dir / r["image"]).exists()]
    if a.order == "time":
        todo.sort(key=lambda r: (r["id"], r["datetime"]))
    else:
        random.Random(a.seed).shuffle(todo)
    print(f"\n{len(pts)} coiled points, {len(sc)} already scored, {len(todo)} to score. ESC to stop "
          "(run 'score' again to continue).")
    win = "COIL DIRECTION"
    hist, i, posture = [], 0, None
    if todo:
        cv2.namedWindow(win)
    while i < len(todo):
        r = todo[i]
        posture = posture or r["posture_model"]
        changed = "" if posture == r["posture_model"] else "  (corrected)"
        header = [(f"{r['id']}  |  {r['datetime']}  |  {i + 1} / {len(todo)}   ({len(sc)} / {len(pts)} scored)",
                   (235, 235, 235)),
                  (f"posture: {posture.upper()}{changed}      C = curled   I = intermediate", (90, 220, 255)),
                  ("follow the body from the HEAD (centre) to the TAIL (outside): it turns ...", (235, 235, 235)),
                  ("1/R clockwise   2/L counterclockwise   3 unclear   4 not coiled   SPACE skip   B back   ESC quit",
                   (235, 235, 235))]
        cv2.imshow(win, _canvas(CC.imread(co.dir / r["image"]), header))
        key = cv2.waitKeyEx(0)
        if key < 0 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        c = key & 0xFF
        if c in (27, ord("q"), ord("Q")):
            break
        if c in (ord("c"), ord("C")):
            posture = CURLED
            continue
        if c in (ord("i"), ord("I")):
            posture = INTER
            continue
        if c in (ord("b"), ord("B")):
            if hist:
                i = hist.pop()
                sc.pop(todo[i]["point_id"], None)
                co.save_scores(sc)
                posture = None
            continue
        if c == 32:
            i, posture = i + 1, None
            continue
        lb = DIR_KEYS.get(c)
        if lb is None:
            continue
        sc[r["point_id"]] = dict(point_id=r["point_id"], direction=lb,
                                 posture="" if lb == NOT_COILED else posture, scored_at=CC.now())
        co.save_scores(sc)
        hist.append(i)
        i, posture = i + 1, None
    cv2.destroyAllWindows()
    left = sum(r["point_id"] not in sc for r in pts)
    print(pd.Series([v["direction"] for v in sc.values()], dtype=str).value_counts().to_string())
    if left:
        print(f"\n{left} points left to score; the report uses what is scored ('{NOT_SCORED}' for the rest).")
    cmd_report(prj, a)


# =========================================================================================
# report
# =========================================================================================
def is_day(t, day):
    a, b = [int(x[:2]) * 60 + int(x[3:5]) for x in day.split("-")]
    m = t.dt.hour * 60 + t.dt.minute
    return (m >= a) & (m < b)


def results_table(prj, co, every_min, day):
    """One row per grid slot and animal: posture (hand-corrected), direction, phase."""
    g = grid(prj, every_min)
    sc = co.scores()
    g["point_id"] = g["video_key"] + "_" + g["id"] + "_" + g["interval"].astype(str)
    s = g["point_id"].map(lambda k: sc.get(k, {}))
    g["direction"] = [x.get("direction", NOT_SCORED) if c else "" for x, c in zip(s, g["label"].isin(COILED))]
    g["posture"] = [x.get("posture") or lab if lab in COILED else lab for x, lab in zip(s, g["label"])]
    nc = g["direction"] == NOT_COILED                 # hand says: not coiled -> not a coiled point
    g.loc[nc, "direction"] = ""
    g.loc[nc, "posture"] = "Non-curling (hand)"
    g["present"] = g["label"] != "No millipede"
    g["phase"] = np.where(is_day(g["slot"], day), "day", "night")
    return g[["id", "video_name", "slot", "label", "posture", "direction", "present", "phase", "point_id"]]


def bouts_table(g, every_min):
    out = []
    for aid, x in g.groupby("id", sort=False):
        x = x.sort_values("slot")
        cur = None
        for r in x.itertuples():
            d = r.direction if r.direction in (CW, CCW) else None
            coiled = r.direction != ""
            cont = cur is not None and (r.slot - cur["end"]).total_seconds() <= every_min * 60 + 1
            if coiled and d is None and cont:          # unclear / not scored inside a bout: keep going
                cur["end"] = r.slot
                continue
            if d is not None and cont and d == cur["direction"]:
                cur["end"], cur["n_points"] = r.slot, cur["n_points"] + 1
                continue
            if cur is not None:
                out.append(cur)
                cur = None
            if d is not None:
                cur = dict(id=aid, direction=d, start=r.slot, end=r.slot, n_points=1, phase=r.phase)
        if cur is not None:
            out.append(cur)
    b = pd.DataFrame(out, columns=["id", "direction", "start", "end", "n_points", "phase"])
    b["duration_h"] = (b["n_points"] * every_min / 60).round(2)
    return b


def cmd_report(prj, a=None):
    from scipy.stats import binomtest, fisher_exact
    co = Coil(prj)
    if not co.points() or not co.scores():
        print("Nothing scored yet: run 'score' first.")
        return
    day = getattr(a, "day", None) or "06:45-18:45"
    every = float(getattr(a, "every", None) or 10)
    h_pt = every / 60
    g = results_table(prj, co, every, day)
    g.to_csv(co.dir / "results.csv", index=False)
    b = bouts_table(g, every)
    b.to_csv(co.dir / "bouts.csv", index=False)
    ids = [i for i in prj.ids if i in set(g["id"])]

    rows, summ = [], []
    for aid in ids + ["ALL"]:
        x = g if aid == "ALL" else g[g["id"] == aid]
        bb = b if aid == "ALL" else b[b["id"] == aid]
        nbc = int((bb["direction"] == CW).sum())
        tab = [[int(((bb.phase == ph) & (bb.direction == d)).sum()) for d in (CW, CCW)] for ph in ("day", "night")]
        p_dn = round(fisher_exact(tab)[1], 4) if all(sum(t) for t in tab) else np.nan
        summ.append(dict(id=aid, recorded_h=round(x["present"].sum() * h_pt, 2), n_bouts=len(bb),
                         n_bouts_clockwise=nbc, n_bouts_counterclockwise=len(bb) - nbc,
                         mean_bout_h_clockwise=round(bb[bb.direction == CW].duration_h.mean(), 2),
                         mean_bout_h_counterclockwise=round(bb[bb.direction == CCW].duration_h.mean(), 2),
                         p_preference_bouts=round(binomtest(nbc, len(bb), 0.5).pvalue, 4) if len(bb) else np.nan,
                         n_bouts_cw_day=tab[0][0], n_bouts_ccw_day=tab[0][1],
                         n_bouts_cw_night=tab[1][0], n_bouts_ccw_night=tab[1][1], p_day_vs_night_bouts=p_dn))
        for gname, post in GROUPS:
            for ph in ("day", "night", "day + night"):
                y = x if ph == "day + night" else x[x["phase"] == ph]
                rec = y["present"].sum() * h_pt
                yc = y[y["posture"].isin(post) & (y["direction"] != "")]
                n = {d: int((yc["direction"] == d).sum()) for d in (CW, CCW, UNCLEAR, NOT_SCORED)}
                rows.append(dict(group=gname, id=aid, phase=ph, recorded_h=round(rec, 2),
                                 clockwise_h=round(n[CW] * h_pt, 2), counterclockwise_h=round(n[CCW] * h_pt, 2),
                                 unclear_h=round(n[UNCLEAR] * h_pt, 2), not_scored_h=round(n[NOT_SCORED] * h_pt, 2),
                                 pct_recorded_clockwise=round(100 * n[CW] * h_pt / rec, 1) if rec else np.nan,
                                 pct_recorded_counterclockwise=round(100 * n[CCW] * h_pt / rec, 1) if rec else np.nan,
                                 pct_clockwise_of_coiled=round(100 * n[CW] / (n[CW] + n[CCW]), 1)
                                 if n[CW] + n[CCW] else np.nan, n_points=sum(n.values())))
    dn, summ = pd.DataFrame(rows), pd.DataFrame(summ)
    dn.to_csv(co.dir / "day_night.csv", index=False)
    summ.to_csv(co.dir / "summary.csv", index=False)

    c = g[g["direction"].isin([CW, CCW])].copy()
    c["hour"] = c["slot"].dt.hour
    hourly = c.groupby(["id", "hour"]).agg(n_points=("direction", "size"),
                                           pct_clockwise=("direction", lambda v: round(100 * (v == CW).mean(), 1)))
    hourly.reset_index().to_csv(co.dir / "hourly.csv", index=False)
    plots(co, g, dn, ids, day, every)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    show = dn[dn.phase != "day + night"][["group", "id", "phase", "recorded_h", "clockwise_h", "counterclockwise_h",
                                          "unclear_h", "not_scored_h", "pct_clockwise_of_coiled"]]
    print(f"\nDay ({day}) vs night, hours coiled in each direction:\n" + show.to_string(index=False))
    print("\nBouts (curled + intermediate):\n" + summ.to_string(index=False))
    print(f"\nResults in {co.dir}: day_night.csv, summary.csv, bouts.csv, results.csv, hourly.csv, plots/")


def plots(co, g, dn, ids, day, every):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    d = co.dir / "plots"
    d.mkdir(parents=True, exist_ok=True)
    a0, a1 = day.split("-")
    parts = [(CW, "clockwise_h"), (CCW, "counterclockwise_h"), (UNCLEAR, "unclear_h"), (NOT_SCORED, "not_scored_h")]

    # ---- 1. % of the recorded time coiled in each direction, day vs night, by posture group
    panels = ["ALL"] + ids
    fig, axs = plt.subplots(len(GROUPS), len(panels), figsize=(2.4 * len(panels) + 1.2, 3.1 * len(GROUPS) + 0.8),
                            sharey="row", squeeze=False)
    for r, (gname, _) in enumerate(GROUPS):
        for ax, aid in zip(axs[r], panels):
            x = dn[(dn.group == gname) & (dn.id == aid)].set_index("phase").reindex(["day", "night"])
            bottom = np.zeros(2)
            for lab, col in parts:
                v = (100 * x[col] / x["recorded_h"]).fillna(0).to_numpy()
                ax.bar([0, 1], v, 0.6, bottom=bottom, color=COLORS[lab])
                bottom += v
            for k, ph in enumerate(["day", "night"]):
                q = x.loc[ph]
                if q["recorded_h"] > 0:
                    ax.text(k, bottom[k], f"{q['clockwise_h']:.1f} h\n{q['counterclockwise_h']:.1f} h",
                            ha="center", va="bottom", fontsize=7)
            ax.set_xticks([0, 1], ["day", "night"])
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title("all animals" if aid == "ALL" else aid, fontsize=10)
        axs[r, 0].set_ylabel(f"{gname}\n% of recorded time", fontsize=9)
        top = max(5.0, max(a.get_ylim()[1] for a in axs[r]))
        axs[r, 0].set_ylim(0, top * 1.2)
    fig.legend(handles=[Patch(color=COLORS[l], label=l) for l, _ in parts], ncol=4, loc="upper center", fontsize=8)
    fig.text(0.5, 0.005, f"one point every {every:g} min; day = {day}; numbers: hours clockwise / counterclockwise; "
             "% of the time the animal was in the chamber", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(d / "coil_day_night.png", dpi=130)
    plt.close(fig)

    # ---- 2. timeline: one marker per coiled point (colour = direction, shape = posture)
    fig, ax = plt.subplots(figsize=(16, 1.2 + 0.8 * len(ids)))
    t0, t1 = g["slot"].min(), g["slot"].max()
    x = t0.floor("D") - pd.Timedelta(days=1)
    while x < t1:
        s, e = x + pd.Timedelta(a0 + ":00"), x + pd.Timedelta(a1 + ":00")
        ax.axvspan(e, s + pd.Timedelta(days=1), color="0.15", alpha=0.08, lw=0)
        x += pd.Timedelta(days=1)
    for i, aid in enumerate(ids):
        y = g[g["id"] == aid]
        absent = y[~y["present"]]
        ax.scatter(absent["slot"], np.full(len(absent), i), s=6, c="#F5B7B1", marker="|")
        for post, mk in ((CURLED, "o"), (INTER, "^")):
            for lab in (CW, CCW, UNCLEAR, NOT_SCORED):
                z = y[(y["posture"] == post) & (y["direction"] == lab)]
                ax.scatter(z["slot"], np.full(len(z), i), s=16, c=COLORS[lab], marker=mk, edgecolors="none")
    ax.set_yticks(range(len(ids)), ids)
    ax.set_ylim(-0.6, len(ids) - 0.4)
    ax.set_xlim(t0, t1)
    loc = mdates.AutoDateLocator(minticks=6, maxticks=16)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    h = [Patch(color=COLORS[l], label=l) for l in (CW, CCW, UNCLEAR, NOT_SCORED)] + \
        [Line2D([], [], marker="o", ls="", color="k", label="curled"),
         Line2D([], [], marker="^", ls="", color="k", label="intermediate"),
         Line2D([], [], marker="|", ls="", color="#F5B7B1", label="no millipede")]
    ax.legend(handles=h, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.25), frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(d / "coil_timeline.png", dpi=130)
    plt.close(fig)

    # ---- 3. % clockwise by hour of the day (curled + intermediate)
    c = g[g["direction"].isin([CW, CCW])].copy()
    c["hod"] = c["slot"].dt.hour
    fig, axs = plt.subplots(len(ids) + 1, 1, figsize=(12, 1.8 * (len(ids) + 1) + 1), sharex=True, squeeze=False)
    a, bnd = [int(x[:2]) + int(x[3:5]) / 60 for x in (a0, a1)]
    for ax, aid in zip(axs[:, 0], ["all animals"] + ids):
        y = c if aid == "all animals" else c[c["id"] == aid]
        pct = y.groupby("hod")["direction"].apply(lambda v: 100 * (v == CW).mean()).reindex(range(24))
        n = y.groupby("hod").size().reindex(range(24), fill_value=0)
        ax.axvspan(0, a, color="0.15", alpha=0.08, lw=0)
        ax.axvspan(bnd, 24, color="0.15", alpha=0.08, lw=0)
        ax.bar(pct.index + 0.5, pct.fillna(0), 0.8, color=COLORS[CW])
        ax.bar(pct.index + 0.5, (100 - pct).where(n > 0, 0), 0.8, bottom=pct.fillna(0), color=COLORS[CCW])
        for hh in range(24):
            ax.text(hh + 0.5, 101, str(n[hh]), ha="center", va="bottom", fontsize=6.5, color="0.4")
        ax.axhline(50, color="k", lw=0.6, ls=":")
        ax.set_ylim(0, 112)
        ax.set_ylabel(f"{aid}\n% clockwise", fontsize=9)
    axs[-1, 0].set_xlim(0, 24)
    axs[-1, 0].set_xticks(range(0, 25, 2))
    axs[-1, 0].set_xlabel("hour of the day (grey = night); curled + intermediate; number above a bar = points scored")
    fig.tight_layout()
    fig.savefig(d / "coil_by_hour.png", dpi=130)
    plt.close(fig)


# =========================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=str(CC.DEFAULT_PROJECT), help="curl_classifier_claude project folder")
    p.add_argument("--every", type=float, default=10, help="minutes between grid points")
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("score", help="score the direction of the coiled points by hand")
    s.add_argument("--order", choices=["random", "time"], default="random")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--day", default="06:45-18:45", help="lights on, HH:MM-HH:MM")
    s = sp.add_parser("report", help="tables and plots from the scores")
    s.add_argument("--day", default="06:45-18:45", help="lights on, HH:MM-HH:MM")
    a = p.parse_args()
    prj = CC.Project(a.project).require()
    print(f"=== coil_direction_claude | {a.cmd} | project: {prj.dir}")
    {"score": cmd_score, "report": cmd_report}[a.cmd](prj, a)


if __name__ == "__main__":
    main()
