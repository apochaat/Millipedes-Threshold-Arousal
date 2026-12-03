#!/usr/bin/env python3
"""
coil_direction_claude.py - direction of coiling (clockwise / counterclockwise) of millipedes in long
top-view videos, SCORED BY HAND, and the time spent coiled in each direction by day and by night.
Extension of curl_classifier_claude.py: it uses the SAME project folder (chambers, videos, posture
predictions) and needs no stimulus.

Definition (seen from above, as in the video): follow the body FROM THE HEAD (centre of the coil) TO
THE TAIL (outside); it turns clockwise or counterclockwise on the screen.

Method
    1. The posture predictions of curl_classifier_claude (one interval every 10 s) give the coiling
       EPISODES of each animal: consecutive intervals scored Curling or Intermediate, without a gap.
    2. Each episode gets CHECKPOINTS: its first interval, then one every --every minutes (default 10)
       while it lasts, so that a change of direction inside a long episode is seen.
    3. You score every checkpoint by hand (photo of the chamber at that moment). Photos are shown in
       random order (animals, days and nights mixed) so that the previous answer does not bias the next.
    4. Every coiled interval takes the direction of the last checkpoint at or before it in its episode
       (the first checkpoint for the intervals before it). Time in each direction = sum of these
       intervals. A checkpoint scored "not coiled" (posture error) removes its intervals from the
       coiled time.

Over time
    % of the recorded time spent coiled clockwise / counterclockwise, by day and by night (--day =
    lights-on hours), per animal and for all animals; also per hour of the day.
    Episode direction = the direction it spent most time in. Each episode is one "decision" of the
    animal, so tests count episodes, not intervals (intervals of one episode are not independent):
    preference = exact binomial test of the clockwise episodes vs 50 %; day vs night = Fisher exact
    test on the episodes starting by day vs by night.

Workflow (after curl_classifier_claude.py setup / sample / label / train / predict on the videos)
    python coil_direction_claude.py --project P score   [--every 10] [--order time]   (resumable)
    python coil_direction_claude.py --project P report  [--day 06:45-18:45]

Keys while scoring: 1 or R = clockwise, 2 or L = counterclockwise, 3 = unclear,
4 = not coiled (posture error / no animal), SPACE skip, B back (undo), ESC stop. Saved after every
answer; run 'score' again to continue. 'score' runs 'report' when every checkpoint is scored.

Outputs in <project>/coil/: checkpoints.csv, scores.csv, photos/, results/<animal>_intervals.csv,
results/<animal>_episodes.csv, summary.csv, day_night.csv, hourly.csv,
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

CW, CCW, UNCLEAR, NOT_COILED = "clockwise", "counterclockwise", "unclear", "not coiled"
NOT_SCORED = "not scored"
COILED = ("Curling", "Intermediate")
COLORS = {CW: "#D9622B", CCW: "#1F6FB4", UNCLEAR: "#BBBBBB", NOT_SCORED: "#E3D9A6"}
CP_FIELDS = ["cp_id", "id", "video_key", "video_name", "episode", "interval", "frame", "datetime", "image"]
SCORE_FIELDS = ["cp_id", "label", "scored_at"]
KEYS = {ord("1"): CW, ord("r"): CW, ord("R"): CW, ord("2"): CCW, ord("l"): CCW, ord("L"): CCW,
        ord("3"): UNCLEAR, ord("4"): NOT_COILED}


class Coil:
    def __init__(self, prj):
        self.prj = prj
        self.dir = prj.dir / "coil"

    cp_csv = property(lambda s: s.dir / "checkpoints.csv")
    scores_csv = property(lambda s: s.dir / "scores.csv")

    def checkpoints(self):
        return CC.read_csv(self.cp_csv)

    def scores(self):
        return {r["cp_id"]: r for r in CC.read_csv(self.scores_csv)}

    def save_scores(self, sc):
        CC.write_csv(self.scores_csv, list(sc.values()), SCORE_FIELDS)


# =========================================================================================
# posture intervals and episodes
# =========================================================================================
def postures(prj):
    """All posture intervals of the project (every scored video), sorted by animal and time."""
    parts = sorted(prj.parts_dir.glob("*.csv"))
    if not parts:
        sys.exit("No posture predictions: run curl_classifier_claude.py predict on the videos first.")
    p = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in parts], ignore_index=True)
    p = p[p["label"] != ""].copy()
    p["interval"] = p["interval"].astype(int)
    p["tstart"] = pd.to_datetime(p["start_datetime"])
    p["dur"] = (pd.to_datetime(p["end_datetime"]) - p["tstart"]).dt.total_seconds()
    return p.sort_values(["id", "tstart"]).reset_index(drop=True)


def add_episodes(p, interval):
    """Column 'episode' (id_video_n) for the coiled intervals, '' for the others. A gap in the
    recording (> 1.5 intervals) or a change of video ends an episode."""
    ep = np.full(len(p), "", dtype=object)
    coiled = p["label"].isin(COILED).to_numpy()
    t0 = p["tstart"].to_numpy()
    t1 = pd.to_datetime(p["end_datetime"]).to_numpy()
    ids, vids = p["id"].to_numpy(), p["video_key"].to_numpy()
    n, k = 0, None
    for i in range(len(p)):
        if not coiled[i]:
            k = None
            continue
        new = (k is None or ids[i] != ids[i - 1] or vids[i] != vids[i - 1]
               or (t0[i] - t1[i - 1]) / np.timedelta64(1, "s") > 1.5 * interval)
        if new:
            n += 1
            k = f"{ids[i]}_{n:05d}"
        ep[i] = k
    p["episode"] = ep
    return p


def make_checkpoints(prj, co, every_min):
    """Checkpoints of every episode (first interval, then one every every_min). Existing checkpoints
    (and their scores) are kept; new episodes (new videos) add new ones."""
    p = add_episodes(postures(prj), prj.s("interval_s"))
    old = {r["cp_id"]: r for r in co.checkpoints()}
    rows = dict(old)
    for e, g in p[p["episode"] != ""].groupby("episode", sort=False):
        last = None
        for r in g.itertuples():
            if last is None or (r.tstart - last).total_seconds() >= every_min * 60 - 1e-6:
                cp = f"{r.video_key}_{r.id}_{r.interval}"
                if cp not in rows:
                    rows[cp] = dict(cp_id=cp, id=r.id, video_key=r.video_key, video_name=r.video_name,
                                    episode=e, interval=r.interval, frame=r.frame,
                                    datetime=r.start_datetime, image=f"photos/{CC.safe_name(cp)}.jpg")
                last = r.tstart
    CC.write_csv(co.cp_csv, list(rows.values()), CP_FIELDS)
    return list(rows.values())


def extract_photos(prj, co, cps):
    """Full-resolution chamber photo of every checkpoint (one pass per video, only missing photos)."""
    animals = {an["id"]: an for an in prj.cfg["animals"]}
    vids = prj.videos()
    todo = {}
    for r in cps:
        if not (co.dir / r["image"]).exists():
            todo.setdefault(r["video_key"], {}).setdefault(int(r["frame"]), []).append(r)
    for key, need in todo.items():
        vr = vids.get(key)
        if vr is None or not Path(vr["video_path"]).exists():
            print(f"{key}: video not found - its checkpoints cannot be shown")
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
    canvas = np.full((disp.shape[0] + 110, W, 3), 25, np.uint8)
    x0 = (W - disp.shape[1]) // 2
    canvas[110:110 + disp.shape[0], x0:x0 + disp.shape[1]] = disp
    for r, line in enumerate(header):
        cv2.putText(canvas, line, (12, 24 + 24 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def cmd_score(prj, a):
    co = Coil(prj)
    cps = make_checkpoints(prj, co, a.every)
    extract_photos(prj, co, cps)
    sc = co.scores()
    todo = [r for r in cps if r["cp_id"] not in sc and (co.dir / r["image"]).exists()]
    if a.order == "time":
        todo.sort(key=lambda r: (r["id"], r["datetime"]))
    else:
        random.Random(a.seed).shuffle(todo)
    print(f"\n{len(cps)} checkpoints, {len(sc)} already scored, {len(todo)} to score. ESC to stop "
          "(run 'score' again to continue).")
    win = "COIL DIRECTION"
    hist, i = [], 0
    if todo:
        cv2.namedWindow(win)
    while i < len(todo):
        r = todo[i]
        header = [f"{r['id']}  |  {r['datetime']}  |  {i + 1} / {len(todo)}   ({len(sc)} / {len(cps)} scored)",
                  "follow the body from the HEAD (centre) to the TAIL (outside): it turns ...",
                  "1/R clockwise   2/L counterclockwise   3 unclear   4 not coiled   SPACE skip   B back   ESC quit"]
        cv2.imshow(win, _canvas(CC.imread(co.dir / r["image"]), header))
        key = cv2.waitKeyEx(0)
        if key < 0 or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        c = key & 0xFF
        if c in (27, ord("q"), ord("Q")):
            break
        if c in (ord("b"), ord("B")):
            if hist:
                i = hist.pop()
                sc.pop(todo[i]["cp_id"], None)
                co.save_scores(sc)
            continue
        if c == 32:
            i += 1
            continue
        lb = KEYS.get(c)
        if lb is None:
            continue
        sc[r["cp_id"]] = dict(cp_id=r["cp_id"], label=lb, scored_at=CC.now())
        co.save_scores(sc)
        hist.append(i)
        i += 1
    cv2.destroyAllWindows()
    left = sum(r["cp_id"] not in sc for r in cps)
    print(pd.Series([v["label"] for v in sc.values()], dtype=str).value_counts().to_string())
    if left:
        print(f"\n{left} checkpoints left to score. The report is made with what is scored "
              f"(time of unscored episodes = '{NOT_SCORED}').")
    cmd_report(prj, a)


# =========================================================================================
# report
# =========================================================================================
def is_day(t, day):
    a, b = [int(x[:2]) * 60 + int(x[3:5]) for x in day.split("-")]
    m = t.dt.hour * 60 + t.dt.minute
    return (m >= a) & (m < b)


def directions(prj, co):
    """Every posture interval with its direction ('' if not coiled)."""
    p = add_episodes(postures(prj), prj.s("interval_s"))
    cps = pd.DataFrame(co.checkpoints(), columns=CP_FIELDS)
    sc = co.scores()
    cps["label"] = cps["cp_id"].map(lambda c: sc.get(c, {}).get("label", ""))
    cps = cps[cps["label"] != ""]
    cps["interval"] = cps["interval"].astype(int)
    lab = cps.set_index(["video_key", "id", "interval"])["label"]
    d = np.full(len(p), "", dtype=object)
    for e, g in p[p["episode"] != ""].groupby("episode", sort=False):
        idx = g.index.to_numpy()
        keys = list(zip(g["video_key"], g["id"], g["interval"]))
        known = [lab.get(k, "") for k in keys]
        first = next((x for x in known if x), NOT_SCORED)
        cur = first
        for j, x in zip(idx, known):
            cur = x or cur
            d[j] = cur
    p["direction"] = d
    p.loc[p["direction"] == NOT_COILED, "direction"] = ""       # posture error: not coiled time
    return p


def episodes_table(g):
    out = []
    for e, x in g[g["episode"] != ""].groupby("episode", sort=False):
        x = x[x["direction"] != ""]
        if x.empty:
            continue
        t = x.groupby("direction")["dur"].sum()
        cw, ccw = t.get(CW, 0.0), t.get(CCW, 0.0)
        d = x["direction"][x["direction"].isin([CW, CCW])]
        out.append(dict(id=x["id"].iloc[0], episode=e, video_name=x["video_name"].iloc[0],
                        start=x["tstart"].iloc[0], end=x["end_datetime"].iloc[-1],
                        duration_min=round(x["dur"].sum() / 60, 2),
                        clockwise_min=round(cw / 60, 2), counterclockwise_min=round(ccw / 60, 2),
                        unclear_min=round(t.get(UNCLEAR, 0.0) / 60, 2),
                        not_scored_min=round(t.get(NOT_SCORED, 0.0) / 60, 2),
                        direction=CW if cw > ccw else CCW if ccw > cw else UNCLEAR,
                        changes_inside=int((d != d.shift()).iloc[1:].sum()) if len(d) > 1 else 0))
    return pd.DataFrame(out, columns=["id", "episode", "video_name", "start", "end", "duration_min",
                                      "clockwise_min", "counterclockwise_min", "unclear_min",
                                      "not_scored_min", "direction", "changes_inside"])


def hours(g):
    t = g.groupby("direction")["dur"].sum() / 3600
    return {k: round(float(t.get(v, 0.0)), 3) for k, v in
            [("clockwise_h", CW), ("counterclockwise_h", CCW), ("unclear_h", UNCLEAR), ("not_scored_h", NOT_SCORED)]}


def pct_cw(h):
    s = h["clockwise_h"] + h["counterclockwise_h"]
    return round(100 * h["clockwise_h"] / s, 1) if s > 0 else np.nan


def cmd_report(prj, a=None):
    from scipy.stats import binomtest, fisher_exact
    co = Coil(prj)
    if not co.checkpoints() or not co.scores():
        print("Nothing scored yet: run 'score' first.")
        return
    day = getattr(a, "day", None) or "06:45-18:45"
    p = directions(prj, co)
    p["phase"] = np.where(is_day(p["tstart"], day), "day", "night")
    res = co.dir / "results"
    res.mkdir(parents=True, exist_ok=True)
    eps = []
    for aid, g in p.groupby("id", sort=False):
        g[g["direction"] != ""][["id", "video_name", "interval", "start_datetime", "end_datetime", "label",
                                 "episode", "direction", "phase"]].to_csv(res / f"{aid}_intervals.csv", index=False)
        e = episodes_table(g)
        e.to_csv(res / f"{aid}_episodes.csv", index=False)
        eps.append(e)
    eps = pd.concat(eps, ignore_index=True)
    eps["phase"] = np.where(is_day(pd.to_datetime(eps["start"]), day), "day", "night") if len(eps) else []
    ids = [i for i in prj.ids if i in set(p["id"])]

    summ, dn = [], []
    for aid in ids + ["ALL"]:
        g = p if aid == "ALL" else p[p["id"] == aid]
        e = eps if aid == "ALL" else eps[eps["id"] == aid]
        e2 = e[e["direction"].isin([CW, CCW])]
        ncw = int((e2["direction"] == CW).sum())
        h = hours(g)
        summ.append(dict(id=aid, recorded_h=round(g["dur"].sum() / 3600, 2), **h,
                         pct_coiled_time_clockwise=pct_cw(h), n_episodes=len(e), n_episodes_clockwise=ncw,
                         n_episodes_counterclockwise=len(e2) - ncw,
                         p_preference_episodes=round(binomtest(ncw, len(e2), 0.5).pvalue, 4) if len(e2) else np.nan,
                         n_episodes_with_change=int((e["changes_inside"] > 0).sum())))
        tab = []
        for ph in ("day", "night"):
            gp, ep = g[g["phase"] == ph], e2[e2["phase"] == ph]
            rec = gp["dur"].sum() / 3600
            h = hours(gp)
            ncw_p = int((ep["direction"] == CW).sum())
            tab.append([ncw_p, len(ep) - ncw_p])
            dn.append(dict(id=aid, phase=ph, recorded_h=round(rec, 2), **h,
                           pct_recorded_time_clockwise=round(100 * h["clockwise_h"] / rec, 1) if rec else np.nan,
                           pct_recorded_time_counterclockwise=round(100 * h["counterclockwise_h"] / rec, 1) if rec else np.nan,
                           pct_coiled_time_clockwise=pct_cw(h),
                           n_episodes_clockwise=ncw_p, n_episodes_counterclockwise=len(ep) - ncw_p))
        ok = all(sum(r) > 0 for r in tab)
        dn[-1]["p_day_vs_night_episodes"] = dn[-2]["p_day_vs_night_episodes"] = \
            round(fisher_exact(tab)[1], 4) if ok else np.nan
    summ, dn = pd.DataFrame(summ), pd.DataFrame(dn)
    summ.to_csv(co.dir / "summary.csv", index=False)
    dn.to_csv(co.dir / "day_night.csv", index=False)

    c = p[p["direction"].isin([CW, CCW])].copy()
    c["hour"] = c["tstart"].dt.floor("h")
    c["cw_s"] = c["dur"] * (c["direction"] == CW)
    hourly = c.groupby(["id", "hour"]).agg(cw_s=("cw_s", "sum"), tot=("dur", "sum")).reset_index()
    hourly["coiled_min"] = (hourly.tot / 60).round(1)
    hourly["pct_clockwise"] = (100 * hourly.cw_s / hourly.tot).round(1)
    hourly = hourly.drop(columns=["cw_s", "tot"])
    hourly.to_csv(co.dir / "hourly.csv", index=False)
    plots(co, p, dn, hourly, ids, day)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n" + summ.to_string(index=False))
    print(f"\nDay ({day}) vs night:\n" + dn[["id", "phase", "recorded_h", "clockwise_h", "counterclockwise_h",
                                           "unclear_h", "not_scored_h", "pct_coiled_time_clockwise",
                                           "p_day_vs_night_episodes"]].to_string(index=False))
    print(f"\nResults in {co.dir}: summary.csv, day_night.csv, hourly.csv, results/, plots/")


def plots(co, p, dn, hourly, ids, day):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    d = co.dir / "plots"
    d.mkdir(parents=True, exist_ok=True)
    a0, a1 = day.split("-")
    parts = [(CW, "clockwise_h"), (CCW, "counterclockwise_h"), (UNCLEAR, "unclear_h"), (NOT_SCORED, "not_scored_h")]

    # ---- 1. time spent coiled in each direction, day vs night
    panels = ["ALL"] + ids
    fig, axs = plt.subplots(1, len(panels), figsize=(2.3 * len(panels) + 1, 4.2), sharey=True, squeeze=False)
    for ax, aid in zip(axs[0], panels):
        g = dn[dn["id"] == aid].set_index("phase").reindex(["day", "night"])
        bottom = np.zeros(2)
        for lab, col in parts:
            v = (100 * g[col] / g["recorded_h"]).fillna(0).to_numpy()
            ax.bar([0, 1], v, 0.6, bottom=bottom, color=COLORS[lab])
            bottom += v
        for x, ph in enumerate(["day", "night"]):
            r = g.loc[ph]
            if r["recorded_h"] > 0:
                ax.text(x, bottom[x] + 1, f"{r['clockwise_h']:.1f} h\n{r['counterclockwise_h']:.1f} h",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks([0, 1], ["day", "night"])
        ax.set_title("all animals" if aid == "ALL" else aid, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].set_ylabel("% of the recorded time spent coiled")
    top = max(10.0, max(a.get_ylim()[1] for a in axs[0]))
    axs[0, 0].set_ylim(0, top * 1.12)
    fig.legend(handles=[Patch(color=COLORS[l], label=l) for l, _ in parts], ncol=4, loc="upper center",
               fontsize=8)
    fig.text(0.5, 0.01, f"day = {day}; numbers above the bars: hours coiled clockwise / counterclockwise",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(d / "coil_day_night.png", dpi=130)
    plt.close(fig)

    # ---- 2. timeline
    def nights(ax, t0, t1):
        x = t0.floor("D") - pd.Timedelta(days=1)
        while x < t1:
            s, e = x + pd.Timedelta(a0 + ":00"), x + pd.Timedelta(a1 + ":00")
            ax.axvspan(e, s + pd.Timedelta(days=1), color="0.15", alpha=0.08, lw=0)
            x += pd.Timedelta(days=1)

    fig, axs = plt.subplots(len(ids), 1, figsize=(15, 1.2 * len(ids) + 1.2), squeeze=False, sharex=True)
    t0, t1 = p["tstart"].min(), pd.to_datetime(p["end_datetime"]).max()
    for ax, aid in zip(axs[:, 0], ids):
        g = p[p["id"] == aid]
        x0 = mdates.date2num(g["tstart"].dt.to_pydatetime())
        w = g["dur"].to_numpy() / 86400
        for lab, col in [("", "#F2F2F2")] + [(l, COLORS[l]) for l, _ in parts]:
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
    fig.legend(handles=[Patch(color=COLORS[l], label=f"coiled, {l}") for l, _ in parts]
               + [Patch(color="#F2F2F2", label="not coiled")], ncol=5, loc="upper center", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(d / "coil_timeline.png", dpi=130)
    plt.close(fig)

    # ---- 3. by hour of the day
    h = hourly.copy()
    h["hod"] = pd.to_datetime(h["hour"]).dt.hour
    fig, axs = plt.subplots(len(ids) + 1, 1, figsize=(12, 1.8 * (len(ids) + 1) + 1), sharex=True, squeeze=False)
    a, b = [int(x[:2]) + int(x[3:5]) / 60 for x in (a0, a1)]
    for ax, aid in zip(axs[:, 0], ["all animals"] + ids):
        g = h if aid == "all animals" else h[h["id"] == aid]
        cw = (g.pct_clockwise * g.coiled_min).groupby(g.hod).sum()
        tot = g.coiled_min.groupby(g.hod).sum()
        pct = (cw / tot).reindex(range(24))
        ax.axvspan(0, a, color="0.15", alpha=0.08, lw=0)
        ax.axvspan(b, 24, color="0.15", alpha=0.08, lw=0)
        ax.bar(pct.index + 0.5, pct.fillna(0), 0.8, color=COLORS[CW])
        ax.bar(pct.index + 0.5, (100 - pct).where(pct.notna(), 0), 0.8, bottom=pct.fillna(0), color=COLORS[CCW])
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
    s = sp.add_parser("score", help="score the direction of the coiling episodes by hand")
    s.add_argument("--every", type=float, default=10, help="minutes between checkpoints inside an episode")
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
