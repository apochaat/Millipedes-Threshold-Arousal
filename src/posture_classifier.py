"""Posture of the animals with a trained image classifier (replaces the compactness thresholds of step 7).

Classes (scorer's criteria, same as curl_classifier_claude.py):
  Curling       tight coil: a small gap is allowed, but the head AND the tail touch the body
  Intermediate  coiled at the head, but the tail is not (fully) coiled
  Non-curling   straight, U or S shape, or a loose coil (not tight at all)
  No millipede  animal absent (shelter, out of the frame)

Method = curl_classifier_claude.py (copied in src/, used as a library), applied to the ROI crops that
step 7 already cut out (cache.pkl: every stimulus x animal at -30, -25, ... +30 s and -1 s):
each crop is reduced exactly like the classifier's photos (max 256 px, JPEG), described by 576
numbers from a frozen ImageNet MobileNetV3-Small (mean over 4 rotations: orientation does not
matter), and a logistic regression is trained on the hand labels. Accuracy is estimated by
cross-validation where all photos of one stimulus are held out together (photos of the same
stimulus, a few seconds apart, are near copies: splitting them would overestimate the accuracy).
A prediction whose top probability is below THRESHOLD is "Unknown".

    python src/posture_classifier.py import-scores --seed 2   # posture_check sheet(s) -> labels
    python src/posture_classifier.py label [--n 100] [--uncertain]
    python src/posture_classifier.py check                    # counts + contact sheet per class
    python src/posture_classifier.py train                    # CV accuracy, confusion matrix, model
    python src/posture_classifier.py predict                  # every cached crop -> predictions.csv

'label' opens the labelling window of curl_classifier_claude (keys 1 Curl, 2 Non-curl,
3 Intermediate, 4 No millipede, SPACE skip, B undo, ESC stop; saved after every answer).
--uncertain picks the crops the current model is least sure about (best use of labelling time
once a first model exists); otherwise random crops, spread over animals, stimuli and times.
Step 7 then uses predictions.csv automatically (python src/step7_states.py).

Outputs (config.DIR_STATES / "posture_classifier"):
  labels.csv           hand labels (stimulus, animal, t_rel_s, label, source)
  photos/              the photos shown for labelling
  model/               classifier.joblib, training_report.txt, confusion_matrix.png, cv_predictions.csv
  qc/                  labels_<class>.jpg, cv_errors.jpg, predictions_<class>.jpg
  predictions.csv      class and probabilities of every crop
"""
import argparse
import hashlib
import pickle
import random

import cv2
import numpy as np
import pandas as pd

import config as C
import curl_classifier_claude as CC

DIR = C.DIR_STATES / "posture_classifier"
LABELS = DIR / "labels.csv"
PRED = DIR / "predictions.csv"
MODEL = DIR / "model" / "classifier.joblib"
CLASSES = CC.CLASSES                       # Curling, Non-curling, Intermediate, No millipede
UNKNOWN = CC.UNKNOWN
THRESHOLD = 0.6                            # top probability below this -> Unknown
SIDE, QUALITY = 256, 80                    # reduction of the crops (as the classifier's photos)
LABEL_COLS = ["sample_id", "stimulus", "animal", "t_rel_s", "label", "source", "labeled_at", "image"]
FROM_CHECK = {"curled": "Curling", "intermediate": "Intermediate", "non curled": "Non-curling",
              "no millipede": "No millipede"}


# ---------------------------------------------------------------- crops

def load_crops():
    with open(C.DIR_STATES / "cache.pkl", "rb") as f:
        _, _, crops = pickle.load(f)
    return crops


def sid(key):
    n, k, t = key
    return f"s{int(n):03d}_{k}_{float(t):+05.1f}"


def prepared(g):
    """Grey half-size crop of step 7 -> colour image reduced like the classifier's photos."""
    return CC.reduce_crop(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), SIDE, QUALITY)


def keep_keys(crops):
    """Crops of animal x periods not excluded (config.EXCLUDE), as in states.csv."""
    from common import drop_excluded
    states = pd.read_csv(C.DIR_STATES / "states.csv")
    onset = dict(zip(states.stimulus, states.onset_time))
    d = pd.DataFrame([dict(key=k, stimulus=k[0], animal=k[1], onset_time=onset.get(k[0])) for k in crops])
    d = d[d.onset_time.notna()]
    return set(drop_excluded(d, "animal").key)


def read_labels():
    return pd.read_csv(LABELS) if LABELS.exists() else pd.DataFrame(columns=LABEL_COLS)


def save_labels(d):
    DIR.mkdir(parents=True, exist_ok=True)
    d[LABEL_COLS].to_csv(LABELS, index=False)


def photo(key, g):
    rel = f"photos/{sid(key)}.jpg"
    CC.imwrite_jpg(DIR / rel, prepared(g), QUALITY)
    return rel


# ---------------------------------------------------------------- labels

def import_scores(seeds):
    """Labels of the blind posture check (posture_check.py, new criteria) -> labels.csv."""
    import posture_check as PC
    lab = read_labels()
    have = set(lab.sample_id)
    crops = load_crops()
    new = []
    for r in PC.read_scores(seeds).itertuples():
        key = (int(r.stimulus), r.animal, PC.T)
        if r.posture not in FROM_CHECK or key not in crops or sid(key) in have:
            continue
        new.append(dict(sample_id=sid(key), stimulus=key[0], animal=key[1], t_rel_s=key[2],
                        label=FROM_CHECK[r.posture], source=f"posture_check_seed{r.seed}",
                        labeled_at=CC.now(), image=photo(key, crops[key])))
    lab = pd.concat([lab, pd.DataFrame(new)], ignore_index=True)
    save_labels(lab)
    print(f"{len(new)} labels imported, {len(lab)} in total -> {LABELS}")


def label(n=100, uncertain=False, seed=None):
    crops = load_crops()
    lab = read_labels()
    done = set(lab.sample_id)
    keys = [k for k in keep_keys(crops) if sid(k) not in done]
    if uncertain:
        if not PRED.exists():
            raise SystemExit("--uncertain needs a model and its predictions: run train and predict first.")
        p = pd.read_csv(PRED).set_index("sample_id").top_prob
        keys = sorted(keys, key=lambda k: p.get(sid(k), 0))[:n]
    else:
        rng = random.Random(seed)
        rng.shuffle(keys)
        keys = keys[:n]
    rows = lab.to_dict("records")
    todo = []
    for k in keys:
        r = dict(sample_id=sid(k), stimulus=k[0], animal=k[1], t_rel_s=k[2], label="", source="label",
                 labeled_at="", image=photo(k, crops[k]), id=k[1], datetime=f"stimulus {k[0]}  t = {k[2]:+g} s")
        todo.append(r)
    random.Random(seed).shuffle(todo)
    rows_all = rows + todo
    for r in rows_all:
        r.setdefault("id", r["animal"])
        r["label"] = "" if pd.isna(r["label"]) else r["label"]

    def save():
        save_labels(pd.DataFrame([r for r in rows_all if r["label"] in CLASSES]))

    print(f"{len(todo)} photos to label. Saved after every answer; ESC to stop.")
    CC.label_ui(type("P", (), {"dir": DIR})(), todo, rows_all, "label", on_save=save)
    save()
    check()


def check():
    lab = read_labels()
    if lab.empty:
        print("No labels yet.")
        return
    tab = pd.crosstab(lab.animal, lab.label).reindex(columns=CLASSES, fill_value=0)
    tab.loc["TOTAL"] = tab.sum()
    print("\nLabels (animal x class):\n" + tab.to_string())
    rng = random.Random(0)
    for c in CLASSES:
        sel = lab[lab.label == c].to_dict("records")
        rng.shuffle(sel)
        sel = sel[:48]
        CC.montage([CC.imread(DIR / r["image"]) for r in sel], [f"{r['sample_id']}" for r in sel],
                   DIR / "qc" / f"labels_{CC.safe_name(c)}.jpg", title=f"Labelled {c} ({len(sel)} random examples)")
    print(f"Contact sheets: {DIR / 'qc'} (look for photos in the wrong class)")


# ---------------------------------------------------------------- features, training, prediction

def features(keys, crops, enc):
    """Features of crops, cached (model/features.npz) by crop content: redrawn ROIs -> recomputed."""
    f = DIR / "model" / "features.npz"
    cache = {}
    if f.exists():
        z = np.load(f, allow_pickle=False)
        if str(z["encoder"]) == enc.id:
            cache = dict(zip(z["keys"].tolist(), z["X"]))
    tag = {k: sid(k) + "_" + hashlib.md5(crops[k].tobytes()).hexdigest()[:10] for k in keys}
    need = [k for k in keys if tag[k] not in cache]
    for i in range(0, len(need), 32):
        chunk = need[i:i + 32]
        for k, x in zip(chunk, enc([prepared(crops[k]) for k in chunk])):
            cache[tag[k]] = x
        print(f"\r  features {min(i + 32, len(need))}/{len(need)} new crops", end="", flush=True)
    if need:
        print()
        f.parent.mkdir(parents=True, exist_ok=True)
        ks = list(cache)
        np.savez_compressed(f, keys=np.array(ks), X=np.stack([cache[k] for k in ks]), encoder=enc.id)
    return np.stack([cache[tag[k]] for k in keys])


def train(seed=42):
    import joblib
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    crops = load_crops()
    lab = read_labels()
    lab = lab[lab.label.isin(CLASSES)]
    keys = [(int(r.stimulus), r.animal, float(r.t_rel_s)) for r in lab.itertuples()]
    ok = [k in crops for k in keys]
    lab, keys = lab[ok], [k for k, o in zip(keys, ok) if o]
    counts = lab.label.value_counts().reindex(CLASSES, fill_value=0)
    classes = [c for c in CLASSES if counts[c] >= 3]
    print("Labels:", counts.to_dict())
    if not set(CC.POSTURE) <= set(classes):
        raise SystemExit("Need >= 3 labelled photos of Curling AND Non-curling.")
    lab = lab[lab.label.isin(classes)]
    keys = [(int(r.stimulus), r.animal, float(r.t_rel_s)) for r in lab.itertuples()]
    enc = CC.Encoder()
    X = features(keys, crops, enc)
    y = lab.label.to_numpy()
    groups = lab.stimulus.to_numpy()
    k = int(min(5, counts[classes].min(), len(set(groups))))
    lines = [f"Training report  {CC.now()}", f"labelled crops: {len(y)}  {counts[classes].to_dict()}",
             f"encoder: {enc.id}", ""]
    acc = None
    (DIR / "model").mkdir(parents=True, exist_ok=True)
    if k >= 2:
        proba = np.full((len(y), len(classes)), np.nan)
        for tr, te in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y, groups):
            if len(set(y[tr])) < len(classes):
                continue
            m = CC.make_classifier().fit(X[tr], y[tr])
            proba[np.ix_(te, [classes.index(c) for c in m.classes_])] = m.predict_proba(X[te])
        okp = ~np.isnan(proba).any(1)
        pred = np.array(classes)[np.nanargmax(np.where(np.isnan(proba), -1, proba), 1)]
        top = np.nanmax(np.where(np.isnan(proba), -1, proba), 1)
        acc = float((pred[okp] == y[okp]).mean())
        lines += [f"Cross-validation ({k}-fold, all photos of a stimulus held out together) on {okp.sum()} crops",
                  f"accuracy: {acc:.3f}", "", classification_report(y[okp], pred[okp], labels=classes, zero_division=0)]
        cm = confusion_matrix(y[okp], pred[okp], labels=classes)
        lines += ["confusion matrix (rows = manual, columns = predicted):",
                  pd.DataFrame(cm, index=classes, columns=classes).to_string(), "",
                  "probability threshold -> fraction kept / accuracy of kept:"]
        for th in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            keep = okp & (top >= th)
            lines.append(f"  {th:.1f}: kept {keep.mean():5.1%}  accuracy "
                         f"{(pred[keep] == y[keep]).mean() if keep.any() else float('nan'):.3f}")
        CC.plot_confusion(cm, classes, DIR / "model" / "confusion_matrix.png", f"CV accuracy {acc:.2f}")
        cv = lab[["sample_id", "stimulus", "animal", "t_rel_s", "image"]].assign(
            manual=y, predicted=np.where(okp, pred, ""), top_prob=np.where(okp, top.round(3), np.nan))
        cv.to_csv(DIR / "model" / "cv_predictions.csv", index=False)
        wrong = cv[okp & (pred != y)]
        CC.montage([CC.imread(DIR / i) for i in wrong.image[:64]],
                   [f"{r.sample_id[:12]} M:{r.manual[:6]} P:{r.predicted[:6]}" for r in wrong.head(64).itertuples()],
                   DIR / "qc" / "cv_errors.jpg", title=f"Cross-validation errors ({len(wrong)}): manual (M) vs predicted (P)")
    else:
        lines.append("Cross-validation not possible (too few labels).")
    final = CC.make_classifier().fit(X, y)
    joblib.dump(dict(classifier=final, classes=list(final.classes_), encoder_id=enc.id, n_train=len(y),
                     counts=counts.to_dict(), cv_accuracy=acc, trained=CC.now()), MODEL)
    txt = "\n".join(lines)
    CC.atomic_write(DIR / "model" / "training_report.txt", txt)
    print("\n" + txt + f"\nModel -> {MODEL}\nCheck {DIR / 'model' / 'confusion_matrix.png'} and {DIR / 'qc' / 'cv_errors.jpg'}")


def predict(crops=None, quiet=False):
    """Class of every cached crop -> predictions.csv (reused if the model and the crops did not change).
    Returns {(stimulus, animal, t): label} or None if there is no model."""
    import joblib
    if not MODEL.exists():
        return None
    model = joblib.load(MODEL)
    crops = crops if crops is not None else load_crops()
    keys = sorted(crops, key=lambda k: (k[0], k[1], k[2]))
    sig = hashlib.md5((model["trained"] + "|" + "|".join(
        sid(k) + hashlib.md5(crops[k].tobytes()).hexdigest()[:6] for k in keys)).encode()).hexdigest()
    if PRED.exists():
        old = pd.read_csv(PRED)
        if len(old) and old.signature.iloc[0] == sig:
            if not quiet:
                print(f"Using {PRED}")
            return {(int(r.stimulus), r.animal, float(r.t_rel_s)): r.label for r in old.itertuples()}
    print(f"Posture classifier (trained {model['trained']}, CV accuracy {model['cv_accuracy']}) on {len(keys)} crops")
    enc = CC.Encoder()
    if enc.id != model["encoder_id"]:
        raise SystemExit("Encoder differs from the one used for training: run train again.")
    X = features(keys, crops, enc)
    P = model["classifier"].predict_proba(X)
    cls = model["classes"]
    b = P.argmax(1)
    top = P.max(1)
    out = pd.DataFrame(dict(sample_id=[sid(k) for k in keys], stimulus=[k[0] for k in keys],
                            animal=[k[1] for k in keys], t_rel_s=[k[2] for k in keys],
                            label=np.where(top >= THRESHOLD, np.array(cls)[b], UNKNOWN),
                            top_class=np.array(cls)[b], top_prob=top.round(4)))
    for j, c in enumerate(cls):
        out["p_" + c] = P[:, j].round(4)
    out["signature"] = sig
    DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(PRED, index=False)
    rng = np.random.default_rng(0)
    for c in cls + [UNKNOWN]:
        sel = out[out.label == c]
        sel = sel.iloc[rng.permutation(len(sel))[:48]]
        CC.montage([prepared(crops[(r.stimulus, r.animal, r.t_rel_s)]) for r in sel.itertuples()],
                   [f"{r.sample_id} {r.top_prob:.2f}" for r in sel.itertuples()],
                   DIR / "qc" / f"predictions_{CC.safe_name(c)}.jpg", title=f"Predicted {c} ({len(sel)} random examples)")
    print(out.label.value_counts().to_string())
    print(f"-> {PRED}; random examples per class in {DIR / 'qc'}")
    return {(int(r.stimulus), r.animal, float(r.t_rel_s)): r.label for r in out.itertuples()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["import-scores", "label", "check", "train", "predict"])
    p.add_argument("--seed", type=int, nargs="+", default=[2], help="posture_check sheet(s) for import-scores")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--uncertain", action="store_true")
    a = p.parse_args()
    if a.action == "import-scores":
        import_scores(a.seed)
    elif a.action == "label":
        label(a.n, a.uncertain)
    elif a.action == "check":
        check()
    elif a.action == "train":
        train()
    else:
        predict()
