"""Step 7: state of every animal around every stimulus (tables), from -30 s to +30 s.

For each stimulus x animal ROI:
  movement  changed_px every 0.5 s (same method and settings as step 4, see config.py);
            the animal is "moving" when changed_px > MOVE_THRESHOLD.
  posture   every TIMELINE_STEP s (and at -1 s) one frame of the ROI is classified by the trained
            image classifier of posture_classifier.py (hand labels, see that file):
              curled        tight coil: a small gap is allowed, but the head AND the tail touch the body
              intermediate  coiled at the head, but the tail is not (fully) coiled
              non curled    straight, U or S shape, or a loose coil (not tight at all)
              no millipede  animal absent (shelter, out of the frame)
              unknown       the classifier is not sure (top probability < posture_classifier.THRESHOLD)
            Without a trained model (first run), the posture comes from the compactness of the segmented
            animal (curled >= CURLED > intermediate >= STRETCHED > non curled), a rougher method.
            The animal is also segmented (dark body on the lighter floor) to measure its size:
              diameter_px   diameter of the smallest circle containing the animal (full-size video pixels)
              compactness   body area / area of that circle (1 = full disc)
  state     "moving" if moving, else the posture.
            No "awake" / "asleep" label: whether these states are rest / sleep is what the experiment
            tests, so the states only describe what is seen.
  touches_edge  the animal touches the ROI edge: it may be cut, or merged with a wall / the
            neighbouring box -> diameter and posture are less reliable (tighter ROIs in step 3 help).

The ROIs (step 3) are drawn inside the box walls, so the segmentation only drops a thin border
(USE_WALL_MASK = True also removes the pixels that are dark in most frames near the ROI edge, for ROIs
that include walls; it can also erase an animal that rests at the same place for hours).

Times: t_rel_s = time relative to the stimulus onset (negative = before), clock_time = real time.
Animal x periods listed in config.EXCLUDE are left out.

Day vs night (state_stats): % moving (moving vs still, "no millipede" / "unknown" left out) and % curled (among
still animals). Successive stimuli of one animal are not independent, so the unit of the test is
the day / night cycle (a day and the night that follows): exact sign-flip test on the per-cycle
differences % night - % day. With 4 cycles per animal the smallest possible p is 0.125.

    python src/step7_states.py             # everything (~4 s per stimulus, cached afterwards)
    python src/step7_states.py --figures   # only the statistics and figures, from states.csv

Outputs (config.DIR_STATES), the tables also as states.xlsx:
  states_timeline.csv       one row per stimulus x animal x time point (-30, -25, ... +30 s)
  states.csv                one row per stimulus x animal: before (-1 s) / after (+30 s), first movement
  states_summary.csv        counts of each state before the stimulus, per animal, day / night
  states_stats_<when>.csv   day vs night tests, per animal and pooled (when = before / after)
  states_by_hour_<when>.png, states_day_night_<when>.png, states_timeline_<when>.png
  check_<sequence>.jpg      segmented animal (red), smallest circle (yellow), state at -1 s and +30 s
  cache.pkl                 frames read from the videos (rebuilt automatically if stimuli or ROIs change)
"""
import json
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

import config as C
from common import drop_excluded, hours, phase, preprocess, save_csv
from step6_responses import classify_one

DIR_STATES = C.DIR_STATES
# mm per video pixel, ON THE FLOOR of the boxes (the camera sees the top of the 10 cm walls bigger):
# box floor 100 mm ~ 370 px wide in the video -> 0.27 (estimated on 2026-11-26, +/- 10 %).
# The top rim (110 mm) is ~490 px wide -> 0.22 mm/px at the top: do not use it for animals on the floor.
MM_PER_PX = 0.27          # None = diameters in pixels only
WINDOW = (-30, 30)        # s, analysed window around the stimulus
TIMELINE_STEP = 5         # s, one posture measurement every ... s in the timeline table
T_BEFORE, T_AFTER = -1.0, 30.0   # s, time points used for "before" / "after" in states.csv
REST_BEFORE = 10          # s, "moving before" = moving in the last ... s before the stimulus
RESPONSE = C.RESPONSE     # s, response window after the stimulus
SAMPLE = 0.5              # s, movement sampling interval
POSTURE_SCALE = 0.5       # frames for posture are halved (enough for the shape, saves memory)
CURLED, STRETCHED = 0.55, 0.30
NOT_VISIBLE = 0.30
EDGE_BAND = 0.20          # fraction of the ROI size where static dark pixels are treated as walls
ALWAYS_DARK = 0.70        # fraction of frames where a pixel must be dark to count as a wall
USE_WALL_MASK = False     # True for ROIs that include the box walls (see top of the file)
POSTURE_NAMES = {"Curling": "curled", "Intermediate": "intermediate", "Non-curling": "non curled",
                 "No millipede": "no millipede", "Unknown": "unknown"}


def ellipse(s):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))


def posture_times():
    ts = list(np.arange(WINDOW[0], WINDOW[1] + 1e-9, TIMELINE_STEP))
    return sorted({round(float(t), 2) for t in ts + [T_BEFORE, T_AFTER]})


# ---------------------------------------------------------------- reading the video

def read_stimulus(args):
    """changed_px every SAMPLE s over WINDOW, and ROI crops (POSTURE_SCALE) at posture_times()."""
    path, fps, t_on, rois, key = args
    n_lag = int(round(C.LAG * fps))
    f_on = t_on * fps
    samples = {int(round(f_on + k * SAMPLE * fps)): round(k * SAMPLE, 2)
               for k in range(int(WINDOW[0] / SAMPLE), int(WINDOW[1] / SAMPLE) + 1)}
    posture = {int(round(f_on + t * fps)): t for t in posture_times()}
    f0 = max(0, min(min(samples) - n_lag, min(posture)))
    f1 = max(max(samples), max(posture))
    rois_s = {k: tuple(int(round(v * C.SCALE)) for v in r) for k, r in rois.items()}
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    buf, moves, crops, f = {}, [], {}, f0
    while f <= f1:
        ok, frame = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if f in posture:
            for k, (x, y, w, h) in rois.items():
                crops[(k, posture[f])] = cv2.resize(grey[y:y + h, x:x + w], None, fx=POSTURE_SCALE,
                                                    fy=POSTURE_SCALE, interpolation=cv2.INTER_AREA)
        buf[f] = preprocess(grey)
        buf.pop(f - n_lag - 1, None)
        if f in samples and (f - n_lag) in buf:
            for k, (x, y, w, h) in rois_s.items():
                d = buf[f][y:y + h, x:x + w].astype(np.float32) - buf[f - n_lag][y:y + h, x:x + w].astype(np.float32)
                moves.append((k, samples[f], int(np.count_nonzero(np.abs(d - np.median(d)) > C.DIFF_THRESHOLD))))
        f += 1
    cap.release()
    return key, moves, crops


def read_all(jobs):
    """Reads the videos, or reuses cache.pkl if it was made with the same stimuli, ROIs and settings."""
    import pickle
    cache = DIR_STATES / "cache.pkl"
    sig = [(str(j[0]), round(j[2], 3), json.dumps(j[3], sort_keys=True), j[4]) for j in jobs]
    sig += [WINDOW, posture_times(), SAMPLE, POSTURE_SCALE, C.LAG, C.DIFF_THRESHOLD, C.SCALE, C.BLUR]
    if cache.exists():
        with open(cache, "rb") as f:
            old_sig, moves, crops = pickle.load(f)
        if old_sig == sig:
            print(f"Using {cache}")
            return moves, crops
    print(f"Reading {len(jobs)} stimuli (~4 s each with {C.WORKERS} workers)...", flush=True)
    moves, crops = [], {}
    with Pool(max(1, min(C.WORKERS, len(jobs)))) as pool:
        for i, (n, mv, cr) in enumerate(pool.imap_unordered(read_stimulus, jobs), 1):
            moves += [dict(stimulus=n, roi=k, t_rel_s=t, changed_px=v) for k, t, v in mv]
            crops.update({(n, k, t): c for (k, t), c in cr.items()})
            print(f"\r  {i}/{len(jobs)}", end="", flush=True)
    print()
    moves = pd.DataFrame(moves)
    DIR_STATES.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump((sig, moves, crops), f)
    return moves, crops


# ---------------------------------------------------------------- segmentation (on POSTURE_SCALE crops)

def dark_mask(g):
    """Pixels darker than the floor (Otsu threshold, bright reflections ignored)."""
    b = cv2.GaussianBlur(g, (0, 0), 3 * POSTURE_SCALE)
    t, _ = cv2.threshold(np.minimum(b, 150), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (b < float(np.clip(t, 95, 118))).astype(np.uint8)


def wall_mask(crops):
    """Static dark pixels near the ROI edge (box walls, neighbouring box), from all frames of one sequence x ROI."""
    shape = crops[0].shape
    frac = np.mean([dark_mask(c) for c in crops if c.shape == shape], axis=0)
    h, w = shape
    eb = int(EDGE_BAND * min(h, w))
    band = np.ones(shape, bool)
    band[eb:h - eb, eb:w - eb] = False
    walls = cv2.dilate(((frac >= ALWAYS_DARK) & band).astype(np.uint8), ellipse(5)).astype(bool)
    if not USE_WALL_MASK:
        walls[:] = False
    e = int(0.03 * min(h, w))                     # always drop a thin border
    walls[:e], walls[-e:], walls[:, :e], walls[:, -e:] = True, True, True, True
    return walls


def odd(v):
    return int(v) | 1


def segment(g, walls):
    m = dark_mask(g)
    m[walls] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ellipse(odd(19 * POSTURE_SCALE)))   # removes cables and legs
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ellipse(odd(9 * POSTURE_SCALE)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.zeros_like(m)
    return (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)


def shape_of(m):
    """Shape in full-size video pixels."""
    area = int(m.sum())
    if area == 0:
        return dict(area_px=0, diameter_px=np.nan, compactness=np.nan, cx=np.nan, cy=np.nan, r=0, touches_edge=False)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (cx, cy), r = cv2.minEnclosingCircle(max(cs, key=cv2.contourArea))
    k = 1 / POSTURE_SCALE
    h, w = m.shape
    e = int(0.045 * min(h, w))
    edge = bool(m[:e].any() or m[-e:].any() or m[:, :e].any() or m[:, -e:].any())
    return dict(area_px=int(area * k * k), diameter_px=round(2 * r * k, 1),
                compactness=round(area / (np.pi * r * r), 3), cx=cx, cy=cy, r=r, touches_edge=edge)


def posture_of(s, usual_area):
    if s is None:
        return "no frame"
    if s["area_px"] < NOT_VISIBLE * usual_area:
        return "no millipede"
    if s["compactness"] >= CURLED:
        return "curled"
    return "intermediate" if s["compactness"] >= STRETCHED else "non curled"


# ---------------------------------------------------------------- tables

def clock(onset, t_rel):
    return (onset + pd.Timedelta(seconds=float(t_rel))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-5]


def run():
    import step3_rois
    onsets = pd.read_csv(C.DIR_ONSETS / "onsets.csv")
    seqs = step3_rois.sequences()
    on = step3_rois.stimuli_with_sequence(onsets, seqs)
    rois = step3_rois.load_rois()
    skipped = sorted(set(on.sequence) - set(rois))
    if skipped:
        print("No ROI (step 3) for: " + ", ".join(skipped) + " -> these stimuli are skipped")
    on = on[on.sequence.isin(rois)]
    by_name = {s["name"]: s for s in seqs}
    jobs = [(by_name[r.sequence]["video"], by_name[r.sequence]["fps"], r.t_video, rois[r.sequence], int(r.n))
            for r in on.itertuples()]
    moves, crops = read_all(jobs)
    seq_of = dict(zip(on.n.astype(int), on.sequence))

    walls = {}
    for (seq, k) in {(seq_of[n], k) for (n, k, _) in crops}:
        walls[(seq, k)] = wall_mask([c for (n, kk, _), c in crops.items() if kk == k and seq_of[n] == seq])
    masks, shapes = {}, {}
    for key, g in crops.items():
        masks[key] = segment(g, walls[(seq_of[key[0]], key[1])])
        shapes[key] = shape_of(masks[key])
    import posture_classifier
    classified = posture_classifier.predict(crops)
    print("Posture: " + ("trained image classifier (posture_classifier.py)" if classified else
                         "NO trained classifier -> compactness thresholds (rough): see posture_classifier.py"))
    usual = pd.DataFrame([dict(roi=k, area=s["area_px"]) for (n, k, t), s in shapes.items()]) \
        .groupby("roi").area.median().to_dict()

    def is_moving(m, a, b):
        w = m[(m.t_rel_s > a) & (m.t_rel_s <= b)]
        return (bool(w.changed_px.max() > C.MOVE_THRESHOLD) if len(w) else None), \
               (int(w.changed_px.max()) if len(w) else np.nan)

    timeline, rows = [], []
    for r in on.itertuples():
        n, onset = int(r.n), pd.Timestamp(r.onset_time)
        base = dict(stimulus=n, onset_time=clock(onset, 0), phase=phase(onset), sequence=r.sequence)
        for k in rois[r.sequence]:
            m = moves[(moves.stimulus == n) & (moves.roi == k)]
            post = {}
            for t in posture_times():
                s = shapes.get((n, k, t))
                p = posture_of(s, usual[k])
                if classified and (n, k, t) in classified:
                    p = POSTURE_NAMES[classified[(n, k, t)]]
                post[t] = (p, s)
                if t not in np.arange(WINDOW[0], WINDOW[1] + 1e-9, TIMELINE_STEP):
                    continue
                mv, peak = is_moving(m, t - TIMELINE_STEP, t)
                row = dict(base, animal=k, t_rel_s=t, clock_time=clock(onset, t),
                           when="before" if t < 0 else ("stimulus" if t == 0 else "after"),
                           state="moving" if mv else p, moving=mv,
                           max_changed_px=peak, posture=p,
                           diameter_px=s["diameter_px"] if s and p != "no millipede" else np.nan,
                           compactness=s["compactness"] if s else np.nan,
                           touches_edge=s["touches_edge"] if s else None)
                if MM_PER_PX:
                    row["diameter_mm"] = round(row["diameter_px"] * MM_PER_PX, 1)
                timeline.append(row)

            row = dict(base, animal=k)
            for when, t, (a, b) in [("before", T_BEFORE, (-REST_BEFORE, 0)), ("after", T_AFTER, (0, T_AFTER))]:
                p, s = post[t]
                mv, peak = is_moving(m, a, b)
                row.update({f"{when}_t_rel_s": t, f"{when}_clock_time": clock(onset, t),
                            f"{when}_state": "moving" if mv else p,
                            f"{when}_moving": mv, f"{when}_max_changed_px": peak, f"{when}_posture": p,
                            f"{when}_diameter_px": s["diameter_px"] if s and p != "no millipede" else np.nan,
                            f"{when}_compactness": s["compactness"] if s else np.nan,
                            f"{when}_touches_edge": s["touches_edge"] if s else None})
                if MM_PER_PX:
                    row[f"{when}_diameter_mm"] = round(row[f"{when}_diameter_px"] * MM_PER_PX, 1)
            hit = m[(m.t_rel_s > 0) & (m.changed_px > C.MOVE_THRESHOLD)]
            lat = float(hit.t_rel_s.min()) if len(hit) else np.nan
            row["first_move_after_s"] = lat
            row["first_move_clock_time"] = clock(onset, lat) if lat == lat else ""
            cat, lat6, b0, peak = classify_one(m, 0, C.MOVE_THRESHOLD, C.REST, RESPONSE)
            row["response"] = cat                       # same rule as step 6 (relative to the level before)
            row["response_latency_s"] = lat6
            row["response_ratio"] = round(peak / max(b0, 10), 2) if peak == peak else np.nan
            rows.append(row)

    tab = drop_excluded(pd.DataFrame(rows).sort_values(["stimulus", "animal"]), "animal")
    tl = drop_excluded(pd.DataFrame(timeline).sort_values(["stimulus", "animal", "t_rel_s"]), "animal")
    summ = tab.groupby(["animal", "phase", "before_state"]).size().rename("n").reset_index()
    summ["pct"] = (100 * summ.n / summ.groupby(["animal", "phase"]).n.transform("sum")).round(1)
    DIR_STATES.mkdir(parents=True, exist_ok=True)
    for df, name in [(tab, "states"), (tl, "states_timeline"), (summ, "states_summary")]:
        save_csv(df, DIR_STATES / f"{name}.csv")
    try:
        with pd.ExcelWriter(DIR_STATES / "states.xlsx") as xw:
            tab.to_excel(xw, sheet_name="states", index=False)
            tl.to_excel(xw, sheet_name="timeline", index=False)
            summ.to_excel(xw, sheet_name="summary", index=False)
    except Exception as e:                                   # openpyxl missing or file open in Excel
        print(f"states.xlsx not written ({e})")
    check_images(tab, crops, masks, shapes)
    analyse(tab)
    print(f"{len(tab)} stimulus x animal rows, {len(tl)} timeline rows -> {DIR_STATES}")
    print(tab.before_state.value_counts().to_string())
    return tab


def check_images(tab, crops, masks, shapes, size=200, ncol=10):
    """One image per sequence: every stimulus x ROI at -1 s and +30 s with segmentation and state."""
    for seq, part in tab.groupby("sequence"):
        tiles = []
        for r in part.itertuples():
            for when, t in (("before", T_BEFORE), ("after", T_AFTER)):
                key = (r.stimulus, r.animal, t)
                if key not in crops:
                    continue
                c = cv2.cvtColor(crops[key], cv2.COLOR_GRAY2BGR)
                m = masks[key] > 0
                c[m] = (0.5 * c[m] + [0, 0, 127]).astype(np.uint8)
                s = shapes[key]
                if s["area_px"]:
                    cv2.circle(c, (int(s["cx"]), int(s["cy"])), int(s["r"]), (0, 255, 255), 2)
                tl = cv2.resize(c, (size, size))
                st = getattr(r, f"{when}_state")
                d = getattr(r, f"{when}_diameter_px")
                lines = [f"stim {r.stimulus} {r.animal} {t:+.0f} s",
                         getattr(r, f"{when}_clock_time")[11:19],
                         st + (f" D={d:.0f}px" if d == d else "")]
                for i, L in enumerate(lines):
                    cv2.putText(tl, L, (4, 16 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                    cv2.putText(tl, L, (4, 16 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                tiles.append(tl)
        while len(tiles) % ncol:
            tiles.append(np.zeros((size, size, 3), np.uint8))
        img = np.vstack([np.hstack(tiles[i:i + ncol]) for i in range(0, len(tiles), ncol)])
        cv2.imwrite(str(DIR_STATES / f"check_{seq}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


STATE_ORDER = ["moving", "non curled", "intermediate", "curled", "no millipede", "unknown"]
STATE_COLOUR = {"moving": "#D9622B", "non curled": "#A9C8EE", "intermediate": "#5B8FD1",
                "curled": "#1F4E8C", "no millipede": "#B5B5B5", "unknown": "#E3E3E3"}


def shade_night(ax, x0, x1):
    """Grey band where the room lights are off (config.DAY), x in hours of the day."""
    a, b = hours(C.DAY[0]), hours(C.DAY[1])
    for lo, hi in ((x0, a), (b, x1)):
        ax.axvspan(lo, hi, color="0.15", alpha=0.08, lw=0)


def _cosinor_peak(y, h):
    """Hour of maximum probability of a cosinor logistic fit (24 h), descriptive only."""
    import statsmodels.api as sm
    X = np.c_[np.ones(len(y)), np.cos(2 * np.pi * h / 24), np.sin(2 * np.pi * h / 24)]
    try:
        b = sm.Logit(y, X).fit(disp=0, maxiter=100).params
        return (np.degrees(np.arctan2(b[2], b[1])) % 360) / 15
    except Exception:
        return np.nan


def _sign_flip_p(d):
    """Exact two-sided randomisation test on paired differences (each day / night swap equally likely)."""
    import itertools
    d = np.asarray(d, float)
    if len(d) == 0:
        return np.nan
    obs = abs(d.mean())
    means = [abs((d * np.array(sg)).mean()) for sg in itertools.product((1, -1), repeat=len(d))]
    return float(np.mean(np.array(means) >= obs - 1e-12))


def state_stats(states, when="before"):
    """Day vs night of the states, per animal and pooled.

    Two outcomes: 'moving' (moving vs still, 'no millipede' / 'unknown' excluded) and 'curled' (curled vs
    intermediate / non curled, among still animals).
    Successive stimuli of one animal are not independent (state at one hour correlated with the next), so
    the unit of the test is the day / night CYCLE: a day (06:45-18:45) and the night that follows. For each
    complete cycle: difference = % night - % day. Test: exact sign-flip randomisation of these differences
    (if night and day did not differ, swapping them in any cycle would be as likely). With 4 cycles per
    animal the smallest possible p is 0.125: a single animal cannot reach significance; the pooled test
    (all animals' cycles) can.
    Fisher's exact test on all stimuli is given for comparison: it wrongly assumes independent stimuli.
    peak_hour (cosinor logistic fit) is descriptive.
    """
    from scipy.stats import fisher_exact
    s = states.copy()
    s["t"] = pd.to_datetime(s.onset_time)
    s["cycle"] = (s.t - pd.Timedelta(hours=hours(C.DAY[0]))).dt.date
    st = s[f"{when}_state"]
    outcomes = {"moving": st.map(lambda v: 1.0 if v == "moving" else
                                (0.0 if v in STATE_ORDER[1:4] else np.nan)),
                "curled": st.map(lambda v: 1.0 if v == "curled" else
                                 (0.0 if v in STATE_ORDER[1:3] else np.nan))}
    rows = []
    for name, y in outcomes.items():
        g_all = s.assign(y=y).dropna(subset=["y"])
        cyc = g_all.groupby(["animal", "cycle", "phase"]).y.mean().unstack()
        cyc = cyc.dropna(subset=[c for c in ("day", "night") if c in cyc]) * 100
        for r in sorted(g_all.animal.unique()) + ["all"]:
            g = g_all if r == "all" else g_all[g_all.animal == r]
            c = cyc if r == "all" else cyc.loc[[r]] if r in cyc.index.get_level_values(0) else cyc.iloc[:0]
            diff = (c.night - c.day).to_numpy()
            nt = (g.phase == "night").to_numpy()
            yy = g.y.to_numpy()
            tab = [[int(((~nt) & (yy == 1)).sum()), int(((~nt) & (yy == 0)).sum())],
                   [int((nt & (yy == 1)).sum()), int((nt & (yy == 0)).sum())]]
            h = (g.t.dt.hour + g.t.dt.minute / 60).to_numpy()
            rows.append(dict(outcome=name, animal=r, n=len(g), n_day=int((~nt).sum()), n_night=int(nt.sum()),
                             pct_day=100 * yy[~nt].mean(), pct_night=100 * yy[nt].mean(),
                             n_cycles=len(diff), n_cycles_night_higher=int((diff > 0).sum()),
                             mean_cycle_diff_night_minus_day=diff.mean() if len(diff) else np.nan,
                             p_day_night=_sign_flip_p(diff),
                             p_fisher_independent=fisher_exact(tab)[1],
                             peak_hour=np.nan if r == "all" else _cosinor_peak(yy, h)))
    tab = pd.DataFrame(rows)
    save_csv(tab, DIR_STATES / f"states_stats_{when}.csv", float_format="%.4f")
    return tab


def p_txt(p):
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    return f"p={p:.3f} {stars}" if p >= 0.001 else f"p<0.001 {stars}"


def state_figures(states, when="before"):
    """State of each animal (at -1 s or +30 s) vs hour of the day, day vs night, and over the days.
    The p-values come from state_stats()."""
    import matplotlib.pyplot as plt
    d = DIR_STATES
    s = states.copy()
    s["t"] = pd.to_datetime(s.onset_time)
    s["state"] = s[f"{when}_state"]
    s = s[s.state.isin(STATE_ORDER)]          # drops "no frame" (time point after the end of the last video)
    s["hour"] = s.t.dt.hour + s.t.dt.minute / 60
    s["hbin"] = s.t.dt.hour
    rois = sorted(s.animal.unique())
    stt = state_stats(states, when).set_index(["outcome", "animal"])
    label = "-1 s (just before the stimulus)" if when == "before" else "+30 s after the stimulus"
    handles = [plt.Rectangle((0, 0), 1, 1, color=STATE_COLOUR[k]) for k in STATE_ORDER]
    names = STATE_ORDER

    # 1. % of each state per hour of the day: all animals, then one row per animal
    groups = [("all animals", s)] + [(r, s[s.animal == r]) for r in rois]
    fig, axs = plt.subplots(len(groups), 1, figsize=(13, 2.0 * len(groups) + 1.2), sharex=True, squeeze=False)
    for ax, (name, g) in zip(axs[:, 0], groups):
        shade_night(ax, -0.5, 23.5)
        pct = pd.crosstab(g.hbin, g.state, normalize="index").reindex(index=range(24), columns=STATE_ORDER,
                                                                           fill_value=0) * 100
        n = g.groupby("hbin").size().reindex(range(24), fill_value=0)
        bottom = np.zeros(24)
        for k in STATE_ORDER:
            ax.bar(pct.index + 0.92, pct[k], 0.8, bottom=bottom, color=STATE_COLOUR[k], ec="white", lw=1)
            bottom += pct[k].to_numpy()
        for h in range(24):
            ax.text(h + 0.92, 101, str(n[h]), ha="center", va="bottom", fontsize=6.5, color="0.4")
        ax.set_ylim(0, 112)
        ax.set_xlim(-0.2, 24.2)
        ax.set_yticks([0, 50, 100])
        ax.set_ylabel(f"{name}\n% of stimuli", fontsize=9)
        a = stt.loc[("moving", "all" if name == "all animals" else name)]
        peak = "" if np.isnan(a.peak_hour) else f"\npeak ~{int(a.peak_hour):02d}:{int(a.peak_hour % 1 * 60):02d}"
        ax.text(1.005, 0.5, f"% moving\nday {a.pct_day:.0f} %\nnight {a.pct_night:.0f} %\n"
                f"night > day in\n{int(a.n_cycles_night_higher)}/{int(a.n_cycles)} cycles\n{p_txt(a.p_day_night)}{peak}",
                transform=ax.transAxes, fontsize=7, va="center")
        _clean(ax)
    axs[-1, 0].set_xlim(-0.2, 24.2)
    axs[-1, 0].set_xticks(range(0, 25, 2))
    axs[-1, 0].set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)], fontsize=8)
    axs[-1, 0].set_xlabel("time of day (stimuli at ~hh:55; grey = night, lights off "
                          f"{C.DAY[1]}-{C.DAY[0]}); number above a bar = stimuli")
    fig.legend(handles, names, ncol=6, loc="upper center", frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"State of the animals at {label}, by hour of the day", y=0.955, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(d / f"states_by_hour_{when}.png", dpi=120)
    plt.close(fig)

    # 2. day vs night, per animal
    cols = ["all"] + rois
    fig, ax = plt.subplots(figsize=(9, 4.4))
    xt, xl = [], []
    for i, r in enumerate(cols):
        g = s if r == "all" else s[s.animal == r]
        for j, ph in enumerate(("day", "night")):
            x = i * 2.6 + j
            gg = g[g.phase == ph]
            pct = gg.state.value_counts(normalize=True).reindex(STATE_ORDER, fill_value=0) * 100
            b = 0
            for k in STATE_ORDER:
                ax.bar(x, pct[k], 0.85, bottom=b, color=STATE_COLOUR[k], ec="white", lw=1)
                if pct[k] >= 8:
                    ax.text(x, b + pct[k] / 2, f"{pct[k]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if k in ("moving", "curled") else "#222222")
                b += pct[k]
            ax.text(x, 101, f"n={len(gg)}", ha="center", va="bottom", fontsize=7, color="0.4")
            xt.append(x)
            xl.append(f"{'day' if ph == 'day' else 'night'}\n{r}")
        a, c = stt.loc[("moving", r)], stt.loc[("curled", r)]
        ax.text(i * 2.6 + 0.5, 107, f"moving {p_txt(a.p_day_night)}\ncurled {p_txt(c.p_day_night)}",
                ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylim(0, 122)
    ax.set_ylabel("% of stimuli")
    ax.legend(handles, names, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=8)
    ax.set_title(f"State at {label}: day vs night\n(p: night vs day, % moving and % curled among still animals; "
                 "exact test on the day / night cycles)", fontsize=9)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(d / f"states_day_night_{when}.png", dpi=120)
    plt.close(fig)

    # 3. every stimulus over the whole recording
    fig, ax = plt.subplots(figsize=(15, 0.55 * len(rois) + 1.9))
    t0, t1 = s.t.min().floor("D"), s.t.max().ceil("D")
    day = t0
    while day < t1:
        a = day + pd.Timedelta(hours=hours(C.DAY[0]))
        b = day + pd.Timedelta(hours=hours(C.DAY[1]))
        ax.axvspan(day, a, color="0.15", alpha=0.10, lw=0)
        ax.axvspan(b, day + pd.Timedelta(days=1), color="0.15", alpha=0.10, lw=0)
        day += pd.Timedelta(days=1)
    w = pd.Timedelta(minutes=50)
    for i, r in enumerate(rois):
        g = s[s.animal == r]
        ax.bar(g.t, 0.8, w, bottom=i - 0.4, color=[STATE_COLOUR[k] for k in g.state], align="center", lw=0)
    ax.set_yticks(range(len(rois)))
    ax.set_yticklabels(rois)
    ax.set_ylim(len(rois) - 0.5, -0.5)
    ax.set_xlim(s.t.min() - pd.Timedelta(hours=1), s.t.max() + pd.Timedelta(hours=1))
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%H:%M"))
    ax.tick_params(labelsize=8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(handles, names, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False, fontsize=8)
    ax.set_title(f"State of each animal at {label}, every stimulus (grey = night)", fontsize=10)
    fig.tight_layout()
    fig.savefig(d / f"states_timeline_{when}.png", dpi=120)
    plt.close(fig)

def _clean(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def analyse(tab=None):
    """Statistics and figures of the states (states_stats_*.csv, states_*.png), before and after."""
    tab = pd.read_csv(DIR_STATES / "states.csv") if tab is None else tab
    out = {}
    for when in ("before", "after"):
        state_figures(tab, when)
        out[when] = pd.read_csv(DIR_STATES / f"states_stats_{when}.csv")
    return out


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    if "--figures" in sys.argv:                  # only the statistics and figures, from states.csv
        analyse()
    else:
        sys.exit(0 if run() is not None else 1)
