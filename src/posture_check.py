"""Blind manual check of the automatic posture of step 7, and learning of its thresholds.

Manual categories (scorer's criteria):
  curled        tight coil: a small gap is allowed, but the head AND the tail touch the body
  intermediate  coiled at the head, but the tail is not (fully) coiled
  non curled    straight, U or S shape, or a loose coil (not tight at all)
  no millipede  animal absent (shelter, out of the frame)
  unclear       cannot tell
Automatic labels of step 7 use the same names (older names: half-curled -> intermediate,
stretched -> non curled, not visible -> no millipede). The scored sheets can also be used as
training labels of the image classifier: python src/posture_classifier.py import-scores --seed 2

  make     picks N random animal x stimulus pairs (state at -1 s, as in states.csv), about the same
           number from each automatic class, saves one image per pair WITHOUT any label
           (images_seed<S>/img_01.png ...), and an Excel sheet to fill in (posture_scoring_seed<S>.xlsx,
           drop-down list). The automatic answers go to posture_key_seed<S>.csv: do not open it before scoring.
  compare  reads the filled sheet: agreement, Cohen's kappa, confusion table, disagreements (with an
           image of the automatic segmentation). Then LEARNS from the manual scores: shape measures of
           every scored image and the compactness thresholds that best reproduce them.
           Several seeds can be pooled (--seed 2 3) to learn from more images.

    python src/posture_check.py make --seed 2 [--n 60]
    python src/posture_check.py compare --seed 2 [3 ...]

The images come from the frames cached by step 7 (cache.pkl): run step 7 first. Animal x periods of
config.EXCLUDE are not drawn (they are not in states.csv).
"""
import argparse
import pickle

import cv2
import numpy as np
import pandas as pd

import config as C

DIR = C.OUT_DIR / "posture_check"
POSTURES = ["curled", "intermediate", "non curled", "no millipede", "unclear"]
SHAPES = POSTURES[:3]
AUTO_TO_MANUAL = {"curled": "curled", "intermediate": "intermediate", "non curled": "non curled",
                  "no millipede": "no millipede", "unknown": "unclear",
                  # names used by step 7 before the image classifier (compactness thresholds)
                  "half-curled": "intermediate", "stretched": "non curled", "not visible": "no millipede"}
T = -1.0                     # s, time point scored (= "before" in states.csv)
ZOOM = 3                     # the cached crops are half size: x3 = 1.5 x the video pixels


def paths(seed):
    return dict(images=DIR / f"images_seed{seed}", key=DIR / f"posture_key_seed{seed}.csv",
                sheet=DIR / f"posture_scoring_seed{seed}.xlsx")


def load_crops():
    with open(C.DIR_STATES / "cache.pkl", "rb") as f:
        _, _, crops = pickle.load(f)
    return crops


def make(n=60, seed=2):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    P = paths(seed)
    if P["sheet"].exists():
        raise FileExistsError(f"{P['sheet']} already exists (maybe already scored): use another --seed.")
    states = pd.read_csv(C.DIR_STATES / "states.csv")
    states = states[states.before_posture.isin(AUTO_TO_MANUAL)]
    crops = load_crops()
    states = states[[(int(r.stimulus), r.animal, T) in crops for r in states.itertuples()]]
    # about n / 4 per automatic class (all of a class if it has fewer), then shuffled
    per = int(np.ceil(n / states.before_posture.nunique()))
    pick = pd.concat([g.sample(n=min(per, len(g)), random_state=seed)
                      for _, g in states.groupby("before_posture")])
    pick = pick.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)
    pick.insert(0, "image", [f"img_{i + 1:02d}" for i in range(len(pick))])

    out = P["images"]
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("img_*.png"):
        f.unlink()
    for r in pick.itertuples():
        g = crops[(int(r.stimulus), r.animal, T)]
        img = cv2.resize(g, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.putText(img, r.image, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(img, r.image, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imwrite(str(out / f"{r.image}.png"), img)

    key = pick[["image", "stimulus", "animal", "sequence", "onset_time", "phase", "before_clock_time",
                "before_posture", "before_state", "before_compactness", "before_diameter_px",
                "before_touches_edge"]]
    key.to_csv(P["key"], index=False)

    wb = Workbook()
    ws = wb.active
    ws.title = "Scoring"
    ws.append(["image", "posture", "comment"])
    for c in ws[1]:
        c.font = Font(bold=True)
    yellow = PatternFill("solid", fgColor="FFF2CC")
    for i, im in enumerate(pick.image, 2):
        ws.append([im, None, None])
        ws.cell(i, 2).fill = yellow
    dv = DataValidation(type="list", formula1='"' + ",".join(POSTURES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"B2:B{len(pick) + 1}")
    ws.column_dimensions["A"].width = 10
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 50
    ins = wb.create_sheet("Instructions")
    for i, t in enumerate([
            f"Open each image of the folder {out.name} and choose the posture of the animal (column B):",
            "  curled        tight coil: a small gap is allowed, but the head AND the tail touch the body",
            "  intermediate  coiled at the head, but the tail is not (fully) coiled",
            "  non curled    straight, U or S shape, or a loose coil (not tight at all)",
            "  no millipede  animal absent (shelter, out of the frame)",
            "  unclear       cannot tell",
            f"The images show the animal {abs(T):g} s before a stimulus. Score the shape only (not whether it moves).",
            "Do not open the posture_key file before you are done (it holds the automatic answers).",
            f"Then: python src/posture_check.py compare --seed {seed}"], 1):
        ins.cell(i, 1, t)
    ins.column_dimensions["A"].width = 100
    wb.save(P["sheet"])
    print(f"{len(pick)} images -> {out}\nscoring sheet -> {P['sheet']}\n"
          f"automatic answers (do not open yet) -> {P['key']}")


def kappa(a, b):
    """Cohen's kappa between two lists of labels."""
    cats = sorted(set(a) | set(b))
    t = pd.crosstab(pd.Categorical(a, cats), pd.Categorical(b, cats), dropna=False).to_numpy(float)
    n = t.sum()
    po = np.trace(t) / n
    pe = (t.sum(0) * t.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def read_scores(seeds):
    out = []
    for s in seeds:
        P = paths(s)
        key = pd.read_csv(P["key"])
        man = pd.read_excel(P["sheet"], sheet_name="Scoring")
        d = key.merge(man[["image", "posture", "comment"]], on="image")
        d.insert(0, "seed", s)
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["posture"] = d.posture.astype(str).str.strip().str.lower()
    d["auto"] = d.before_posture.map(AUTO_TO_MANUAL)
    return d


def features(d):
    """Shape measures of the automatic segmentation of every scored image (and the overlay images)."""
    import step7_states as S7
    crops = load_crops()
    states = pd.read_csv(C.DIR_STATES / "states.csv")
    seq_of = dict(zip(states.stimulus, states.sequence))
    walls_cache, rows, tiles = {}, [], {}
    for r in d.itertuples():
        seq = seq_of[r.stimulus]
        if (seq, r.animal) not in walls_cache:
            walls_cache[seq, r.animal] = S7.wall_mask(
                [c for (n, k, _), c in crops.items() if k == r.animal and seq_of.get(n) == seq])
        g = crops[(int(r.stimulus), r.animal, T)]
        m = S7.segment(g, walls_cache[seq, r.animal])
        s = S7.shape_of(m)
        f = dict(compactness=s["compactness"], diameter_px=s["diameter_px"], area_px=s["area_px"])
        if s["area_px"]:
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cs, key=cv2.contourArea)
            hull = cv2.contourArea(cv2.convexHull(c))
            (_, _), (w, h), _ = cv2.minAreaRect(c)
            f["solidity"] = round(m.sum() / hull, 3) if hull else np.nan          # area / convex hull
            f["elongation"] = round(max(w, h) / max(min(w, h), 1), 2)            # long / short side
        rows.append(f)
        c = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        c[m > 0] = (0.5 * c[m > 0] + [0, 0, 127]).astype(np.uint8)
        if s["area_px"]:
            cv2.circle(c, (int(s["cx"]), int(s["cy"])), int(s["r"]), (0, 255, 255), 1)
        tiles[r.Index] = cv2.resize(c, (300, 300))
    return pd.DataFrame(rows, index=d.index), tiles


def mosaic(tiles, labels, path, ncol=5):
    imgs = []
    for t, lab in zip(tiles, labels):
        t = t.copy()
        for i, L in enumerate(lab):
            cv2.putText(t, L, (5, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(t, L, (5, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        imgs.append(t)
    while len(imgs) % ncol:
        imgs.append(np.zeros_like(imgs[0]))
    img = np.vstack([np.hstack(imgs[i:i + ncol]) for i in range(0, len(imgs), ncol)])
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def best_thresholds(d):
    """Compactness thresholds (intermediate >= lo, curled >= hi) that best reproduce the manual
    shapes (curled / intermediate / non curled; 'no millipede' and 'unclear' left out)."""
    x = d[d.posture.isin(SHAPES) & d.compactness.notna()]
    grid = np.round(np.arange(0.15, 0.91, 0.01), 2)
    best = (-1, None, None)
    for lo in grid:
        for hi in grid[grid > lo]:
            pred = np.where(x.compactness >= hi, "curled", np.where(x.compactness >= lo, "intermediate",
                                                                       "non curled"))
            ok = (pred == x.posture).sum()
            if ok > best[0]:
                best = (ok, lo, hi)
    return best[1], best[2], best[0], len(x)


def compare(seeds=(2,)):
    import step7_states as S7
    d = read_scores(seeds)
    missing = d[~d.posture.isin(POSTURES)]
    if len(missing):
        print(f"{len(missing)} images not scored: {', '.join(missing.image)}")
    d = d[d.posture.isin(POSTURES)].copy()
    both = d[d.posture != "unclear"]
    agree = both.posture == both.auto
    print(f"\n{len(d)} images scored (seeds {', '.join(map(str, seeds))}), {len(d) - len(both)} 'unclear' left out.")
    print(f"Agreement with the CURRENT thresholds (curled >= {S7.CURLED}, intermediate >= {S7.STRETCHED}): "
          f"{agree.sum()}/{len(both)} = {100 * agree.mean():.0f} %;  "
          f"Cohen's kappa = {kappa(both.posture, both.auto):.2f} (> 0.8 very good, 0.6-0.8 good, 0.4-0.6 moderate)")
    tab = pd.crosstab(d.posture.rename("manual"), d.auto.rename("automatic"), margins=True)
    print("\n" + tab.to_string())

    # learning: shape measures per manual category, best thresholds
    f, tiles = features(d)
    d[f.columns] = f
    print("\nShape measures by MANUAL category (median [min - max]):")
    for col in ["compactness", "solidity", "elongation", "diameter_px"]:
        g = d[d.posture.isin(SHAPES)].groupby("posture")[col]
        print(f"  {col:12s} " + "   ".join(
            f"{k}: {v.median():.2f} [{v.min():.2f}-{v.max():.2f}]" for k, v in g if v.notna().any()))
    lo, hi, ok, n = best_thresholds(d)
    if lo is not None:
        print(f"\nBest compactness thresholds for these scores: intermediate >= {lo}, curled >= {hi} "
              f"-> {ok}/{n} = {100 * ok / n:.0f} % of the curled / intermediate / non curled images")
        d["auto_learned"] = np.where(d.compactness >= hi, "curled",
                                     np.where(d.compactness >= lo, "intermediate", "non curled"))
        x = d[d.posture.isin(SHAPES)]
        print(pd.crosstab(x.posture.rename("manual"), x.auto_learned.rename("learned")).to_string())

    suffix = "_".join(map(str, seeds))
    d.to_csv(DIR / f"posture_comparison_seed{suffix}.csv", index=False)
    tab.to_csv(DIR / f"posture_confusion_seed{suffix}.csv")
    dis = d[d.posture != d.auto]
    cols = ["seed", "image", "animal", "posture", "auto", "compactness", "solidity", "elongation", "comment"]
    print("\nDisagreements (current thresholds):\n" + (dis[cols].to_string(index=False) if len(dis) else "none"))
    if len(dis):
        mosaic([tiles[i] for i in dis.index],
               [[f"s{r.seed} {r.image}", f"manual: {r.posture}", f"auto: {r.auto}",
                 f"compactness {r.compactness}"] for r in dis.itertuples()],
               DIR / f"disagreements_seed{suffix}.jpg")
    # all images sorted by manual category: to see what separates the classes
    order = d.sort_values(["posture", "compactness"])
    mosaic([tiles[i] for i in order.index],
           [[f"s{r.seed} {r.image}", f"manual: {r.posture}", f"compactness {r.compactness}"]
            for r in order.itertuples()], DIR / f"by_manual_category_seed{suffix}.jpg", ncol=8)
    print(f"\nImages -> {DIR / f'disagreements_seed{suffix}.jpg'} and {DIR / f'by_manual_category_seed{suffix}.jpg'}")
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["make", "compare"])
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, nargs="+", default=[2])
    a = p.parse_args()
    make(a.n, a.seed[0]) if a.action == "make" else compare(a.seed)
