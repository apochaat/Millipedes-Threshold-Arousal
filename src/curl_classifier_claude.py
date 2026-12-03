#!/usr/bin/env python3
"""
curl_classifier_claude.py - posture scoring of millipedes (or other animals) in chambers
from long top-view videos: Curling / Non-curling / Intermediate / No millipede.

Method in one paragraph
    A small set of frames is sampled evenly over the recording (equal time strata) and the
    chamber of every animal is cut out, reduced (JPEG, max 256 px) and labelled by hand.
    Each image is turned into a 576-number description by a frozen, ImageNet-pretrained
    MobileNetV3-Small network (averaged over 4 rotations, so the description does not depend
    on the animal's orientation). A logistic-regression classifier is trained on these
    descriptions. Its accuracy is estimated by cross-validation in which whole time blocks
    are held out (neighbouring frames are never split between training and test). The
    classifier then scores one frame per interval (default every 10 s) of every video, for
    every animal, and the results are merged per animal over all videos, with the times of
    Non-curling -> Curling and Curling -> Non-curling transitions.

Workflow (each step can be run alone; everything is stored in ONE project folder)
    setup     draw one rectangle per animal chamber, name the animals (e.g. millipede1..4)
    sample    choose photos per hour per animal; extract the photos in one pass per video
    label     label the photos with the keyboard (1 Curl, 2 Non-curl, 3 Intermediate, 4 No millipede)
    check     label counts + contact sheets per class (look for labelling mistakes)
    train     train the classifier; cross-validated accuracy, confusion matrix, errors sheet
    predict   score videos (files / folders / wildcards); resumable; checkpoints while running
    review    spot-check random predictions by hand -> agreement on new videos (+ more labels)
    report    rebuild the merged per-animal CSVs, transitions and plots (no video decoding)

Run without arguments for a menu, or e.g.:
    python curl_classifier_claude.py setup   --video "F:/Data/Iule/x.avi" --prefix millipede
    python curl_classifier_claude.py sample  --video "F:/Data/Iule/x.avi"
    python curl_classifier_claude.py label
    python curl_classifier_claude.py train
    python curl_classifier_claude.py predict --video "F:/Data/Iule/baseline/*.avi"
Requirements: Python 3.9+, numpy, pandas, opencv-python, scikit-learn, joblib, matplotlib,
torch + torchvision (CPU is enough).
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

VERSION = "claude-1.0"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT = SCRIPT_DIR / "curl_claude_project"

# ---- classes ------------------------------------------------------------------------------
CLASSES = ["Curling", "Non-curling", "Intermediate", "No millipede"]
KEYS = {  # keyboard -> class
    ord("1"): "Curling", ord("c"): "Curling", ord("C"): "Curling",
    ord("2"): "Non-curling", ord("n"): "Non-curling", ord("N"): "Non-curling",
    ord("3"): "Intermediate", ord("i"): "Intermediate", ord("I"): "Intermediate",
    ord("4"): "No millipede", ord("m"): "No millipede", ord("M"): "No millipede",
}
UNKNOWN = "Unknown"            # prediction below the probability threshold (not a label)
STATES = CLASSES + [UNKNOWN]
COLORS = {"Curling": "#e69f00", "Non-curling": "#377eb8", "Intermediate": "#009e73",
          "No millipede": "#555555", UNKNOWN: "#c8c8c8"}
POSTURE = ("Curling", "Non-curling")          # states used for transitions

# ---- defaults (stored in project.json at setup; edit there or override on the command line)
DEFAULT_SETTINGS = {
    "image_max_side": 256,      # saved photos and scored crops are reduced to this size (px)
    "jpeg_quality": 80,         # JPEG quality of saved photos (crops are scored the same way)
    "per_hour": 20,             # training photos per hour per animal (asked in a dialog)
    "interval_s": 10.0,         # one scored frame per interval
    "threshold": 0.6,           # top probability below this -> "Unknown"
    "min_run": 2,               # a posture must last >= min_run intervals to count as a state
    "cv_block_s": 600,          # cross-validation holds out whole 10-min blocks
    "checkpoint_min": 60,       # contact sheet + running proportions every N min of video
    "batch_size": 32,           # crops per neural-network batch
}
ENCODER_ID = "mobilenet_v3_small_IMAGENET1K_V1_sq224_rot4mean"
LABEL_FIELDS = ["sample_id", "id", "video_key", "video_name", "frame", "time_s", "datetime",
                "label", "source", "labeled_at", "image"]
PRED_FIELDS = (["id", "video_name", "video_key", "interval", "frame", "start_s", "end_s",
                "sample_s", "start_datetime", "end_datetime", "sample_datetime", "label",
                "top_class", "top_prob", "decision"] + ["p_" + c for c in CLASSES])
VIDEO_FIELDS = ["video_key", "video_path", "video_name", "size", "fps", "frames", "width",
                "height", "duration_h", "start_datetime", "clock_source", "status", "updated"]


# =========================================================================================
# Small utilities
# =========================================================================================
def now():
    return dt.datetime.now().isoformat(sep=" ", timespec="seconds")


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as h:
        h.write(text)
        h.flush()
        os.fsync(h.fileno())
    os.replace(tmp, path)


def write_csv(path, rows, fields):
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    atomic_write(path, out.getvalue())


def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def imwrite_jpg(path, img, quality):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise OSError(f"Cannot encode {path}")
    buf.tofile(str(path))          # works with non-ASCII Windows paths


def imread(path):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image {path}")
    return img


def reduce_crop(crop, max_side, quality):
    """Reduce a chamber crop exactly as the saved training photos are reduced
    (resize + JPEG round trip), so that training and scoring see the same image quality."""
    h, w = crop.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        crop = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def video_key(video):
    """Path-independent video identifier (file name + size), so a moved drive still matches."""
    p = Path(video)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem).strip("_")[:70]
    return f"{stem}_{p.stat().st_size % 16**6:06x}"


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(s)).strip("_")


def montage(images, captions, out_path, cols=8, tile=170, title=None):
    """Contact sheet of images with captions (used for all visual checks)."""
    if not images:
        return
    rows = math.ceil(len(images) / cols)
    top = 30 if title else 0
    sheet = np.full((top + rows * (tile + 22), cols * tile, 3), 30, np.uint8)
    for k, (img, cap) in enumerate(zip(images, captions)):
        r, c = divmod(k, cols)
        h, w = img.shape[:2]
        s = tile / max(h, w)
        im = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
        y0, x0 = top + r * (tile + 22), c * tile
        sheet[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        cv2.putText(sheet, str(cap)[:34], (x0 + 3, y0 + tile + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (235, 235, 235), 1, cv2.LINE_AA)
    if title:
        cv2.putText(sheet, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    imwrite_jpg(out_path, sheet, 85)


# =========================================================================================
# Tk dialogs (only used when values are not given on the command line)
# =========================================================================================
def _tk():
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    return tk, root


def pick_videos(multiple=True, title="Choose video(s)"):
    tk, root = _tk()
    from tkinter import filedialog
    try:
        types = [("Video files", "*.avi *.mp4 *.mkv *.mov *.m4v *.h264"), ("All files", "*.*")]
        if multiple:
            return list(filedialog.askopenfilenames(title=title, filetypes=types))
        f = filedialog.askopenfilename(title=title, filetypes=types)
        return [f] if f else []
    finally:
        root.destroy()


def ask_int(title, prompt, initial, lo, hi):
    tk, root = _tk()
    from tkinter import simpledialog
    try:
        return simpledialog.askinteger(title, prompt, parent=root, initialvalue=initial, minvalue=lo, maxvalue=hi)
    finally:
        root.destroy()


def ask_string(title, prompt, initial=""):
    tk, root = _tk()
    from tkinter import simpledialog
    try:
        return simpledialog.askstring(title, prompt, parent=root, initialvalue=initial)
    finally:
        root.destroy()


def ask_per_hour(videos_hours, n_ids, default):
    """Dialog: video length (h) x photos per hour per animal -> totals, updated live."""
    import tkinter as tk
    root = tk.Tk()
    root.title("Training photos: per hour per animal")
    root.attributes("-topmost", True)
    total_h = sum(h for _, h in videos_hours)
    lines = "\n".join(f"  {name}: {h:.2f} h" for name, h in videos_hours)
    tk.Label(root, justify="left", font=("Segoe UI", 10),
             text=f"Videos to sample:\n{lines}\nTotal: {total_h:.2f} h   |   animals: {n_ids}\n").pack(padx=14, pady=(12, 0), anchor="w")
    frm = tk.Frame(root)
    frm.pack(padx=14, anchor="w")
    tk.Label(frm, text="Photos per HOUR per animal: ", font=("Segoe UI", 10, "bold")).pack(side="left")
    var = tk.StringVar(value=str(default))
    ent = tk.Entry(frm, textvariable=var, width=8, font=("Segoe UI", 11))
    ent.pack(side="left")
    info = tk.Label(root, justify="left", font=("Segoe UI", 10))
    info.pack(padx=14, pady=8, anchor="w")
    result = {"v": None}

    def update(*_):
        try:
            r = float(var.get())
            per_id = sum(max(1, round(h * r)) for _, h in videos_hours)
            info.config(fg="black", text=(
                f"= {per_id} photos per animal  ({r:g}/h x {total_h:.2f} h)\n"
                f"= {per_id * n_ids} photos to label in total ({n_ids} animals)\n"
                f"Labelling speed ~10-20 photos/min -> ~{per_id * n_ids / 15:.0f} min\n"
                + ("WARNING: < 30 photos per animal is usually too few." if per_id < 30 else "")))
        except ValueError:
            info.config(fg="red", text="Enter a number.")

    def ok(*_):
        try:
            v = float(var.get())
            if v > 0:
                result["v"] = v
                root.destroy()
        except ValueError:
            pass

    var.trace_add("write", update)
    update()
    bf = tk.Frame(root)
    bf.pack(pady=(0, 12))
    tk.Button(bf, text="OK", width=10, command=ok).pack(side="left", padx=6)
    tk.Button(bf, text="Cancel", width=10, command=root.destroy).pack(side="left", padx=6)
    ent.bind("<Return>", ok)
    ent.focus_set()
    root.mainloop()
    return result["v"]


# =========================================================================================
# Project
# =========================================================================================
class Project:
    def __init__(self, folder):
        self.dir = Path(folder).expanduser().resolve()
        self.file = self.dir / "project.json"
        self.cfg = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else None

    # paths ------------------------------------------------------------------------------
    labels_csv = property(lambda s: s.dir / "labels.csv")
    videos_csv = property(lambda s: s.dir / "videos.csv")
    samples_dir = property(lambda s: s.dir / "samples")
    model_dir = property(lambda s: s.dir / "model")
    pred_dir = property(lambda s: s.dir / "predictions")
    parts_dir = property(lambda s: s.dir / "predictions" / "_parts")
    plots_dir = property(lambda s: s.dir / "plots")
    qc_dir = property(lambda s: s.dir / "qc")

    def require(self):
        if self.cfg is None:
            sys.exit(f"No project in {self.dir}. Run the 'setup' step first.")
        return self

    def save(self):
        atomic_write(self.file, json.dumps(self.cfg, indent=2))

    @property
    def ids(self):
        return [a["id"] for a in self.cfg["animals"]]

    def s(self, key):
        return self.cfg["settings"][key]

    # videos -----------------------------------------------------------------------------
    def videos(self):
        return {r["video_key"]: r for r in read_csv(self.videos_csv)}

    def register_video(self, video, recording_start=None):
        """Open the video, check size, find its clock; store it in videos.csv."""
        video = Path(video).expanduser().resolve()
        if not video.is_file():
            raise FileNotFoundError(video)
        key = video_key(video)
        vids = self.videos()
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise IOError(f"Cannot open {video}")
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if not (fps > 0 and n > 0):
            raise ValueError(f"{video.name}: no valid fps / frame count")
        if [w, h] != self.cfg["frame_size"]:
            raise ValueError(f"{video.name}: size {w}x{h} differs from the project ({self.cfg['frame_size']}). "
                             "The chambers cannot be reused: make a new project for this camera setup.")
        old = vids.get(key, {})
        if old.get("start_datetime") and not recording_start:
            start, source = old["start_datetime"], old["clock_source"]
        else:
            start, source = find_clock(video, recording_start)
        row = dict(video_key=key, video_path=str(video), video_name=video.name, size=video.stat().st_size,
                   fps=fps, frames=n, width=w, height=h, duration_h=round(n / fps / 3600, 4),
                   start_datetime=start, clock_source=source, status=old.get("status", "registered"),
                   updated=now())
        vids[key] = row
        write_csv(self.videos_csv, list(vids.values()), VIDEO_FIELDS)
        return row

    def set_status(self, key, status):
        vids = self.videos()
        vids[key]["status"], vids[key]["updated"] = status, now()
        write_csv(self.videos_csv, list(vids.values()), VIDEO_FIELDS)

    # labels -----------------------------------------------------------------------------
    def labels(self):
        return read_csv(self.labels_csv)

    def save_labels(self, rows):
        write_csv(self.labels_csv, rows, LABEL_FIELDS)


# =========================================================================================
# Clock: real time of every frame
# =========================================================================================
TIMERS_RE = re.compile(r"^\s*(\d+)\s+(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d+)")


def timers_file(video):
    p = Path(video)
    return p.with_name(p.stem + "_Timers.txt")


def read_timers(video):
    """Per-frame times from the PiCamera recorder's <video>_Timers.txt (or None)."""
    tf = timers_file(video)
    if not tf.exists():
        return None
    times = []
    with tf.open(encoding="utf-8", errors="ignore") as h:
        for line in h:
            m = TIMERS_RE.match(line)
            if m:
                times.append(m.group(2))
    if not times:
        return None
    return pd.to_datetime(pd.Series(times), format="%Y-%m-%d_%H-%M-%S.%f").to_numpy("datetime64[ms]")


def clock_from_filename(video):
    m = re.search(r"(?<!\d)(\d{4}-\d{2}-\d{2})[T_ ](\d{2})[-:](\d{2})[-:](\d{2})(?:[-_.](\d{1,6}))?(?!\d)",
                  Path(video).name)
    if not m:
        return None
    d, H, M, S, frac = m.groups()
    try:
        return dt.datetime.fromisoformat(f"{d} {H}:{M}:{S}.{(frac or '0').ljust(6, '0')}")
    except ValueError:
        return None


def find_clock(video, explicit=None):
    """Start time of the first frame: --recording-start > Timers.txt > file name > dialog."""
    if explicit:
        return dt.datetime.fromisoformat(explicit).isoformat(sep=" ", timespec="milliseconds"), "manual"
    t = read_timers(video)
    if t is not None:
        return str(pd.Timestamp(t[0]).isoformat(sep=" ", timespec="milliseconds")), "Timers.txt"
    c = clock_from_filename(video)
    if c is not None:
        return c.isoformat(sep=" ", timespec="milliseconds"), "filename+frame/fps"
    while True:
        v = ask_string("Recording start", f"{Path(video).name}\nhas no Timers.txt and no time in its name.\n"
                       "Enter the CAMERA time of the first frame (YYYY-MM-DD HH:MM:SS.mmm):")
        if v is None:
            raise ValueError("A recording start time is required (use --recording-start).")
        try:
            return dt.datetime.fromisoformat(v.strip()).isoformat(sep=" ", timespec="milliseconds"), "manual"
        except ValueError:
            pass


def frame_clock(vrow):
    """Absolute datetime64[ms] of every frame of a registered video."""
    n, fps = int(vrow["frames"]), float(vrow["fps"])
    if vrow["clock_source"] == "Timers.txt":
        t = read_timers(vrow["video_path"])
        if t is not None:
            if len(t) >= n:
                return t[:n]
            extra = t[-1] + (np.arange(1, n - len(t) + 1) * 1000 / fps).astype("timedelta64[ms]")
            return np.concatenate([t, extra])
    t0 = np.datetime64(pd.Timestamp(vrow["start_datetime"]).to_datetime64(), "ms")
    return t0 + (np.arange(n) * 1000 / fps).astype("timedelta64[ms]")


def fmt_dt(x, ms=True):
    if x is None or np.isnat(x):
        return ""
    s = str(pd.Timestamp(x).isoformat(sep=" ", timespec="milliseconds"))
    return s if ms else s[:19]


# =========================================================================================
# Fast sequential frame reader
# =========================================================================================
def read_frames(video, targets, label="", every_pct=5):
    """Yield (frame_index, frame) for the sorted target frames, reading the video ONCE from
    start to end. grab() decodes without colour conversion; retrieve() only for targets.
    (Seeking with CAP_PROP_POS_FRAMES was >100x slower on the PiCamera AVI files.)"""
    targets = sorted(set(int(t) for t in targets))
    if not targets:
        return
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open {video}")
    last = targets[-1]
    p, i, t0, next_pct = 0, 0, time.time(), every_pct
    try:
        while p < len(targets) and cap.grab():
            if i == targets[p]:
                ok, frame = cap.retrieve()
                yield i, (frame if ok else None)
                p += 1
            i += 1
            if 100 * i / (last + 1) >= next_pct:
                el = time.time() - t0
                print(f"  {label} {100 * i / (last + 1):5.1f}%  ({i / el:.0f} frames/s, "
                      f"~{max(0, last - i) / max(i / el, 1e-9) / 60:.1f} min left)", flush=True)
                next_pct += every_pct
        for t in targets[p:]:          # video ended early
            yield t, None
    finally:
        cap.release()


# =========================================================================================
# Step 1: setup
# =========================================================================================
def cmd_setup(prj, a):
    if prj.cfg is not None and not a.force:
        sys.exit(f"A project already exists in {prj.dir}. Use another --project or --force.")
    videos = [a.video] if a.video else pick_videos(False, "Choose a video to draw the chambers on")
    if not videos:
        return
    video = Path(videos[0]).expanduser().resolve()
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    frame = None
    for _, f in read_frames(video, [min(n - 1, 300)], "setup frame", every_pct=101):
        frame = f
    if frame is None:
        sys.exit("Cannot read a frame.")
    count = a.animals or ask_int("Animals", "How many animals / chambers? (1-8)", 4, 1, 8)
    if not count:
        return
    prefix = a.prefix or ask_string("Animal names", "Name prefix (IDs become prefix1, prefix2, ...)", "millipede")
    if not prefix:
        return
    H, W = frame.shape[:2]
    scale = min(1.0, 1400 / W, 850 / H)
    view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    animals = []
    for k in range(1, count + 1):
        aid = f"{safe_name(prefix)}{k}"
        win = f"Draw chamber of {aid} ({k}/{count}), ENTER = ok, ESC = cancel"
        x, y, w, h = cv2.selectROI(win, view, fromCenter=False, showCrosshair=False)
        cv2.destroyAllWindows()
        if w <= 0 or h <= 0:
            sys.exit("Cancelled - nothing saved.")
        X, Y = int(round(x / scale)), int(round(y / scale))
        Wd, Hd = min(W - X, int(round(w / scale))), min(H - Y, int(round(h / scale)))
        animals.append(dict(id=aid, x=X, y=Y, w=Wd, h=Hd))
        cv2.rectangle(view, (int(x), int(y)), (int(x + w), int(y + h)), (40, 220, 40), 2)
        cv2.putText(view, aid, (int(x) + 4, int(y) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 220, 40), 2)
    prj.dir.mkdir(parents=True, exist_ok=True)
    prj.cfg = dict(version=VERSION, created=now(), classes=CLASSES, animals=animals,
                   frame_size=[W, H], setup_video=str(video), settings=dict(DEFAULT_SETTINGS))
    prj.save()
    big = frame.copy()
    for an in animals:
        cv2.rectangle(big, (an["x"], an["y"]), (an["x"] + an["w"], an["y"] + an["h"]), (40, 220, 40), 3)
        cv2.putText(big, an["id"], (an["x"] + 6, an["y"] + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 220, 40), 3)
    imwrite_jpg(prj.dir / "chambers.jpg", big, 85)
    prj.register_video(video, a.recording_start)
    print(f"Project created: {prj.dir}\n  animals: {', '.join(prj.ids)}\n  check: {prj.dir / 'chambers.jpg'}")


# =========================================================================================
# Step 2: sample training photos
# =========================================================================================
def strata_frames(n_frames, n_samples, rng, exclude=()):
    """One random frame in each of n_samples equal time strata (avoiding already used frames)."""
    out, exclude = [], set(exclude)
    for i in range(n_samples):
        lo, hi = i * n_frames // n_samples, max(i * n_frames // n_samples + 1, (i + 1) * n_frames // n_samples)
        for _ in range(20):
            f = rng.randrange(lo, hi)
            if f not in exclude:
                break
        out.append(f)
    return sorted(set(out))


def cmd_sample(prj, a):
    prj.require()
    files = expand_videos(a.video) if a.video else pick_videos(True, "Choose video(s) to sample training photos from")
    if not files:
        return
    vrows = [prj.register_video(v, a.recording_start) for v in files]
    per_hour = a.per_hour or ask_per_hour([(r["video_name"], float(r["duration_h"])) for r in vrows],
                                          len(prj.ids), prj.s("per_hour"))
    if not per_hour:
        return
    prj.cfg["settings"]["per_hour"] = per_hour
    prj.save()
    rows = prj.labels()
    have = {(r["video_key"], int(r["frame"])) for r in rows}
    rng = random.Random(a.seed)
    for vr in vrows:
        n, hours = int(vr["frames"]), float(vr["duration_h"])
        k = max(1, round(hours * per_hour))
        used = {f for (vk, f) in have if vk == vr["video_key"]}
        frames = strata_frames(n, k, rng, used)
        print(f"\n{vr['video_name']}: {hours:.2f} h x {per_hour:g}/h = {len(frames)} frames x {len(prj.ids)} animals")
        clock = frame_clock(vr)
        t_rel = (clock - clock[0]) / np.timedelta64(1, "s")
        new = 0
        for f, frame in read_frames(vr["video_path"], frames, "extracting", every_pct=10):
            if frame is None:
                continue
            for an in prj.cfg["animals"]:
                crop = frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]]
                small = reduce_crop(crop, prj.s("image_max_side"), 100)
                stamp = pd.Timestamp(clock[f]).strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]
                rel = f"samples/{an['id']}/{an['id']}_{stamp}_f{f:07d}.jpg"
                imwrite_jpg(prj.dir / rel, small, prj.s("jpeg_quality"))
                rows.append(dict(sample_id=f"{vr['video_key']}_f{f:07d}_{an['id']}", id=an["id"],
                                 video_key=vr["video_key"], video_name=vr["video_name"], frame=f,
                                 time_s=round(float(t_rel[f]), 3), datetime=fmt_dt(clock[f]), label="",
                                 source="sample", labeled_at="", image=rel))
                new += 1
        prj.save_labels(rows)
        print(f"  {new} photos saved in {prj.samples_dir}")
    print("\nNext: python curl_classifier_claude.py label")


# =========================================================================================
# Step 3: labelling UI (also used by 'review')
# =========================================================================================
BUTTONS = [(15, "1 Curl", "Curling"), (215, "2 Non-curl", "Non-curling"),
           (415, "3 Intermediate", "Intermediate"), (615, "4 No millipede", "No millipede")]


def _label_canvas(img, header, counts):
    disp = cv2.resize(img, None, fx=2.4, fy=2.4, interpolation=cv2.INTER_LINEAR)
    if disp.shape[0] > 620:
        s = 620 / disp.shape[0]
        disp = cv2.resize(disp, None, fx=s, fy=s)
    W = max(820, disp.shape[1] + 20)
    canvas = np.full((disp.shape[0] + 150, W, 3), 25, np.uint8)
    x0 = (W - disp.shape[1]) // 2
    canvas[150:150 + disp.shape[0], x0:x0 + disp.shape[1]] = disp
    for r, line in enumerate(header):
        cv2.putText(canvas, line, (12, 24 + 24 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1, cv2.LINE_AA)
    for x, txt, cls in BUTTONS:
        col = tuple(int(COLORS[cls][i:i + 2], 16) for i in (5, 3, 1))     # hex -> BGR
        cv2.rectangle(canvas, (x, 98), (x + 190, 138), col, -1)
        cv2.putText(canvas, f"{txt} ({counts.get(cls, 0)})", (x + 8, 124), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def label_ui(prj, todo, rows_all, title="label", on_save=None):
    """Keyboard / mouse labelling of the rows in `todo` (dicts with id, datetime, image).
    Labels are written into the dicts and saved after every answer."""
    win = f"CURL {title} | 1 Curl  2 Non-curl  3 Intermediate  4 No millipede"
    clicks = []

    def mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and 98 <= y <= 138:
            for bx, _, cls in BUTTONS:
                if bx <= x <= bx + 190:
                    clicks.append(cls)

    history, i = [], 0
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, mouse)
    while i < len(todo):
        r = todo[i]
        img = imread(prj.dir / r["image"])
        counts = {}
        for x in rows_all:
            if x["id"] == r["id"] and x["label"] in CLASSES:
                counts[x["label"]] = counts.get(x["label"], 0) + 1
        header = [f"{r['id']}  |  {r['datetime']}  |  photo {i + 1} / {len(todo)}",
                  "keys: 1/C Curl  2/N Non-curl  3/I Intermediate  4/M No millipede",
                  "SPACE skip   B undo   Q/ESC save and quit      (counts for this animal in brackets)"]
        cv2.imshow(win, _label_canvas(img, header, counts))
        clicks.clear()
        while True:
            key = cv2.waitKeyEx(40)
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                cv2.destroyAllWindows()
                return False
            cls = clicks.pop(0) if clicks else None
            if cls is None and key < 0:
                continue
            k = key & 0xFF if key >= 0 else -1
            if cls is None and k in (ord("q"), ord("Q"), 27):
                cv2.destroyAllWindows()
                return False
            if cls is None and k in (ord("b"), ord("B")):
                if history:
                    j = history.pop()
                    todo[j]["label"], todo[j]["labeled_at"] = "", ""
                    on_save and on_save()
                    i = j
                break
            if cls is None and k == 32:
                i += 1
                break
            cls = cls or KEYS.get(k)
            if cls:
                r["label"], r["labeled_at"] = cls, now()
                history.append(i)
                on_save and on_save()
                i += 1
                break
    cv2.destroyAllWindows()
    return True


def cmd_label(prj, a):
    prj.require()
    rows = prj.labels()
    todo = [r for r in rows if not r["label"]]
    if a.relabel:
        todo = [r for r in rows if r["label"] == a.relabel]
    if not todo:
        print("Nothing to label. Run 'sample' first (or --relabel CLASS to revisit a class).")
        return
    random.Random(a.seed).shuffle(todo)          # random order: no drift over time / animals
    print(f"{len(todo)} photos to label. Saved after every answer; ESC to stop, rerun to continue.")
    done = label_ui(prj, todo, rows, "label", on_save=lambda: prj.save_labels(rows))
    prj.save_labels(rows)
    cmd_check(prj, a)
    if not done:
        print("Paused. Rerun 'label' to continue.")


# =========================================================================================
# Step 4: check labels
# =========================================================================================
def cmd_check(prj, a=None):
    prj.require()
    rows = [r for r in prj.labels() if r["label"] in CLASSES]
    if not rows:
        print("No labels yet.")
        return
    df = pd.DataFrame(rows)
    tab = pd.crosstab(df["id"], df["label"]).reindex(columns=CLASSES, fill_value=0)
    tab.loc["TOTAL"] = tab.sum()
    unl = sum(1 for r in prj.labels() if not r["label"])
    print("\nLabel counts (animal x class):\n" + tab.to_string() + f"\nunlabelled: {unl}")
    prj.qc_dir.mkdir(parents=True, exist_ok=True)
    tab.to_csv(prj.qc_dir / "label_counts.csv")
    rng = random.Random(0)
    for c in CLASSES:
        sel = [r for r in rows if r["label"] == c]
        rng.shuffle(sel)
        sel = sel[:48]
        montage([imread(prj.dir / r["image"]) for r in sel], [f"{r['id']} {r['datetime'][11:19]}" for r in sel],
                prj.qc_dir / f"labels_{safe_name(c)}.jpg", title=f"Labelled {c} ({len(sel)} random examples)")
    low = [c for c in CLASSES if tab.loc["TOTAL", c] < 10]
    if low:
        print(f"Few examples (<10) of: {', '.join(low)}. Classes with < 3 examples are not trained.")
    print(f"Contact sheets: {prj.qc_dir}/labels_<class>.jpg  -> look for photos in the wrong sheet "
          "(fix with: label --relabel <class>).")


# =========================================================================================
# Step 5: image features + training
# =========================================================================================
class Encoder:
    """Frozen ImageNet MobileNetV3-Small; features averaged over 0/90/180/270 deg rotations."""

    def __init__(self, device="auto"):
        if os.environ.get("CURL_TEST_ENCODER"):        # offline code test only, not for real data
            self.test, self.id = True, "TEST_pixels16"
            return
        self.test = False
        import torch
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        self.torch, self.id = torch, ENCODER_ID
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        if self.device == "cpu":
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        print(f"Loading MobileNetV3-Small (ImageNet) on {self.device} ...", flush=True)
        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        m.classifier = torch.nn.Identity()
        self.model = m.to(self.device).eval()
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]

    def __call__(self, images):
        if self.test:
            f = [np.mean([np.rot90(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (16, 16)), k).ravel()
                          for k in range(4)], 0) for im in images]
            f = np.asarray(f, np.float32)
            return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)
        torch = self.torch
        sq = []
        for im in images:
            h, w = im.shape[:2]
            s = 224 / max(h, w)
            small = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))))
            box = np.full((224, 224, 3), 127, np.uint8)
            y, x = (224 - small.shape[0]) // 2, (224 - small.shape[1]) // 2
            box[y:y + small.shape[0], x:x + small.shape[1]] = small[:, :, ::-1]
            for k in range(4):
                sq.append(np.ascontiguousarray(np.rot90(box, k).transpose(2, 0, 1)))
        x = torch.from_numpy(np.stack(sq)).to(self.device, dtype=torch.float32) / 255
        with torch.inference_mode():
            f = self.model((x - self.mean) / self.std).reshape(len(images), 4, -1).mean(1).cpu().numpy()
        return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-8)


def features_for(prj, rows, enc, batch):
    """Features of labelled photos, cached in model/feature_cache.npz (only new photos computed)."""
    cache_f = prj.model_dir / "feature_cache.npz"
    cache = {}
    if cache_f.exists():
        z = np.load(cache_f, allow_pickle=False)
        if str(z["encoder"]) == enc.id:
            cache = dict(zip(z["keys"].tolist(), z["X"]))
    need = [r for r in rows if r["image"] not in cache]
    for i in range(0, len(need), batch):
        chunk = need[i:i + batch]
        for r, f in zip(chunk, enc([imread(prj.dir / r["image"]) for r in chunk])):
            cache[r["image"]] = f
        print(f"  features {min(i + batch, len(need))}/{len(need)} new photos", flush=True)
    if need:
        prj.model_dir.mkdir(parents=True, exist_ok=True)
        keys = list(cache)
        np.savez_compressed(cache_f, keys=np.array(keys), X=np.stack([cache[k] for k in keys]), encoder=enc.id)
    return np.stack([cache[r["image"]] for r in rows])


def make_classifier():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))


def cmd_train(prj, a):
    prj.require()
    import joblib
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    rows = [r for r in prj.labels() if r["label"] in CLASSES]
    counts = {c: sum(r["label"] == c for r in rows) for c in CLASSES}
    print("Labels:", counts)
    classes = [c for c in CLASSES if counts[c] >= 3]
    skipped = [c for c in CLASSES if c not in classes]
    if len(classes) < 2 or not set(POSTURE) <= set(classes):
        sys.exit("Need >= 3 labelled photos of Curling AND Non-curling (more is much better).")
    if skipped:
        print(f"Not trained (< 3 examples): {skipped} - the model will never predict them.")
    rows = [r for r in rows if r["label"] in classes]
    enc = Encoder(a.device)
    X = features_for(prj, rows, enc, prj.s("batch_size"))
    y = np.array([r["label"] for r in rows])
    block = prj.s("cv_block_s")
    groups = np.array([f"{r['video_key']}_{int(float(r['time_s']) // block)}" for r in rows])

    # ---- cross-validation: whole time blocks held out ------------------------------------
    n_groups, min_count = len(set(groups)), min(counts[c] for c in classes)
    k = min(5, n_groups, min_count)
    report_lines = [f"Training report  {now()}", f"labelled photos used: {len(rows)}  classes: {classes}",
                    f"counts: { {c: counts[c] for c in classes} }", f"encoder: {enc.id}", ""]
    proba = np.full((len(y), len(classes)), np.nan)
    if k >= 2:
        if n_groups >= k:
            cv, how = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=a.seed), f"{k}-fold, held-out {block / 60:g}-min blocks"
            splits = cv.split(X, y, groups)
        else:
            cv, how = StratifiedKFold(n_splits=k, shuffle=True, random_state=a.seed), f"{k}-fold (photos, NOT blocks: optimistic)"
            splits = cv.split(X, y)
        for tr, te in splits:
            if len(set(y[tr])) < len(classes):
                continue
            m = make_classifier().fit(X[tr], y[tr])
            order = list(m.classes_)
            proba[np.ix_(te, [classes.index(c) for c in order])] = m.predict_proba(X[te])
        ok = ~np.isnan(proba).any(1)
        pred = np.array(classes)[np.nanargmax(np.where(np.isnan(proba), -1, proba), 1)]
        top = np.nanmax(np.where(np.isnan(proba), -1, proba), 1)
        acc = float((pred[ok] == y[ok]).mean())
        report_lines += [f"Cross-validation ({how}) on {ok.sum()} photos", f"accuracy: {acc:.3f}", "",
                         classification_report(y[ok], pred[ok], labels=classes, zero_division=0)]
        cm = confusion_matrix(y[ok], pred[ok], labels=classes)
        report_lines += ["confusion matrix (rows = true, columns = predicted):",
                         pd.DataFrame(cm, index=classes, columns=classes).to_string(), "",
                         "probability threshold -> fraction kept / accuracy of kept:"]
        for th in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            keep = ok & (top >= th)
            report_lines.append(f"  {th:.1f}: kept {keep.mean():5.1%}  accuracy {(pred[keep] == y[keep]).mean() if keep.any() else float('nan'):.3f}")
        plot_confusion(cm, classes, prj.model_dir / "confusion_matrix.png", f"CV accuracy {acc:.2f} ({how})")
        cvrows = [dict(sample_id=r["sample_id"], id=r["id"], datetime=r["datetime"], image=r["image"],
                       true=y[j], predicted=pred[j] if ok[j] else "", top_prob=round(float(top[j]), 3) if ok[j] else "")
                  for j, r in enumerate(rows)]
        write_csv(prj.model_dir / "cv_predictions.csv", cvrows, list(cvrows[0]))
        wrong = [j for j in range(len(rows)) if ok[j] and pred[j] != y[j]]
        montage([imread(prj.dir / rows[j]["image"]) for j in wrong[:64]],
                [f"T:{y[j][:9]} P:{pred[j][:9]}" for j in wrong[:64]], prj.qc_dir / "cv_errors.jpg",
                title=f"Cross-validation errors ({len(wrong)}) - true (T) vs predicted (P): label mistakes?")
    else:
        acc = None
        report_lines.append("Cross-validation not possible (too few photos / blocks per class).")
    # ---- final model on all labels ---------------------------------------------------------
    final = make_classifier().fit(X, y)
    prj.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(classifier=final, classes=list(final.classes_), encoder_id=enc.id,
                     animals=prj.cfg["animals"], frame_size=prj.cfg["frame_size"],
                     image_max_side=prj.s("image_max_side"), jpeg_quality=prj.s("jpeg_quality"),
                     n_train=len(rows), counts=counts, cv_accuracy=acc, trained=now()),
                prj.model_dir / "classifier.joblib")
    txt = "\n".join(report_lines)
    atomic_write(prj.model_dir / "training_report.txt", txt)
    print("\n" + txt)
    print(f"Model saved: {prj.model_dir / 'classifier.joblib'}")
    print(f"Check: {prj.model_dir / 'confusion_matrix.png'} and {prj.qc_dir / 'cv_errors.jpg'}")


def plot_confusion(cm, classes, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center",
                    color="white" if norm[i, j] > .5 else "black", fontsize=9)
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true (manual label)"); ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


# =========================================================================================
# Step 6: predict
# =========================================================================================
def expand_videos(items, exts=(".avi", ".mp4", ".mkv", ".mov", ".m4v", ".h264")):
    items = items if isinstance(items, (list, tuple)) else [items]
    out = []
    for it in items:
        if os.path.isdir(it):
            out += [os.path.join(it, f) for f in sorted(os.listdir(it)) if f.lower().endswith(exts)]
        else:
            out += sorted(glob.glob(it)) or ([it] if os.path.exists(it) else [])
    return out


def load_model(prj):
    import joblib
    f = prj.model_dir / "classifier.joblib"
    if not f.exists():
        sys.exit("No trained model. Run 'train' first.")
    m = joblib.load(f)
    if m["animals"] != prj.cfg["animals"]:
        sys.exit("The model was trained with other chambers. Retrain ('train').")
    return m


def cmd_predict(prj, a):
    prj.require()
    files = expand_videos(a.video) if a.video else pick_videos(True, "Choose video(s) to score (same camera setup)")
    if not files:
        return
    model = load_model(prj)
    enc = Encoder(a.device)
    if enc.id != model["encoder_id"]:
        sys.exit("Encoder differs from the one used for training. Retrain.")
    interval = a.interval or prj.s("interval_s")
    threshold = a.threshold if a.threshold is not None else prj.s("threshold")
    for v in files:
        try:
            vr = prj.register_video(v, a.recording_start)
        except Exception as e:
            print(f"SKIP {v}: {e}")
            continue
        predict_video(prj, vr, model, enc, interval, threshold, a.overwrite)
    cmd_report(prj, a)


def predict_video(prj, vr, model, enc, interval, threshold, overwrite=False):
    key, fps, n = vr["video_key"], float(vr["fps"]), int(vr["frames"])
    ids, animals = prj.ids, prj.cfg["animals"]
    part = prj.parts_dir / f"{key}.csv"
    meta_f = prj.parts_dir / f"{key}.json"
    meta = dict(interval_s=interval, threshold=threshold, model_trained=model["trained"], frames=n)
    if part.exists() and not overwrite:
        old = json.loads(meta_f.read_text()) if meta_f.exists() else None
        if old != meta:
            print(f"{vr['video_name']}: settings or model changed since the last run -> rescoring.")
            part.unlink()
    if overwrite and part.exists():
        part.unlink()
    atomic_write(meta_f, json.dumps(meta, indent=2))
    step = max(1, int(round(interval * fps)))
    bins = math.ceil(n / step)
    done = set()
    if part.exists():
        cnt = {}
        for r in read_csv(part):
            cnt[int(r["interval"])] = cnt.get(int(r["interval"]), 0) + 1
        done = {k for k, c in cnt.items() if c == len(ids)}
        if len(done) == bins:
            print(f"{vr['video_name']}: already scored ({bins} intervals). Use --overwrite to rescore.")
            prj.set_status(key, "complete")
            return
    clock = frame_clock(vr)
    t_rel = (clock - clock[0]) / np.timedelta64(1, "s")
    todo = [k for k in range(bins) if k not in done]
    target = {min(n - 1, k * step + step // 2): k for k in todo}
    print(f"\n{vr['video_name']}: {n / fps / 3600:.2f} h, {bins} intervals of {interval:g} s x {len(ids)} animals "
          f"({len(done)} done before)")
    prj.set_status(key, "predicting")
    new_file = not part.exists()
    part.parent.mkdir(parents=True, exist_ok=True)
    fh = part.open("a", encoding="utf-8", newline="")
    w = csv.DictWriter(fh, fieldnames=PRED_FIELDS)
    if new_file:
        w.writeheader()
    classes = model["classes"]
    side, q = model["image_max_side"], model["jpeg_quality"]
    batch, buf = max(1, prj.s("batch_size") // len(ids)), []
    ck_every = prj.s("checkpoint_min") * 60
    next_ck = float(t_rel[min(target)]) + ck_every if target else 0
    recent = {i: [] for i in ids}
    running = {i: {s: 0 for s in STATES} for i in ids}

    def flush():
        imgs = [c for _, _, c in buf if c is not None]
        P = model["classifier"].predict_proba(enc(imgs)) if imgs else []
        j = 0
        for row, aid, crop in buf:
            if crop is None:
                row.update(label=UNKNOWN, decision="decode_failed")
            else:
                p = P[j]; j += 1
                b = int(np.argmax(p))
                row.update(top_class=classes[b], top_prob=round(float(p[b]), 4),
                           label=classes[b] if p[b] >= threshold else UNKNOWN,
                           decision="model" if p[b] >= threshold else "low_confidence")
                for c, pv in zip(classes, p):
                    row["p_" + c] = round(float(pv), 4)
                recent[aid] = (recent[aid] + [(crop, f"{row['label']} {row['top_prob']:.2f}")])[-6:]
            running[aid][row["label"]] += 1
            w.writerow(row)
        fh.flush(); os.fsync(fh.fileno())
        buf.clear()

    try:
        for f, frame in read_frames(vr["video_path"], target, "scoring"):
            k = target[f]
            s0, s1 = k * step, min(n, (k + 1) * step) - 1
            for an in animals:
                crop = None
                if frame is not None:
                    crop = reduce_crop(frame[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]], side, q)
                row = dict(id=an["id"], video_name=vr["video_name"], video_key=key, interval=k, frame=f,
                           start_s=round(float(t_rel[s0]), 3), end_s=round(float(t_rel[s1]) + 1 / fps, 3),
                           sample_s=round(float(t_rel[f]), 3), start_datetime=fmt_dt(clock[s0]),
                           end_datetime=fmt_dt(clock[s1]), sample_datetime=fmt_dt(clock[f]),
                           label="", top_class="", top_prob="", decision="")
                row.update({"p_" + c: "" for c in CLASSES})
                buf.append((row, an["id"], crop))
            if len(buf) >= batch * len(ids):
                flush()
            if t_rel[f] >= next_ck:                      # ---- checkpoint: look while it runs
                flush()
                checkpoint(prj, vr, t_rel[f], recent, running)
                next_ck += ck_every
        flush()
    except KeyboardInterrupt:
        flush()
        fh.close()
        print("Stopped. Rerun the same 'predict' command to continue where it stopped.")
        raise
    fh.close()
    checkpoint(prj, vr, t_rel[-1], recent, running, final=True)
    prj.set_status(key, "complete")


def checkpoint(prj, vr, t, recent, running, final=False):
    tag = "final" if final else f"{int(t // 3600):02d}h{int(t % 3600 // 60):02d}m{int(t % 60):02d}s"
    imgs, caps = [], []
    for aid, lst in recent.items():
        for crop, cap in lst:
            imgs.append(crop); caps.append(f"{aid}: {cap}")
    out = prj.qc_dir / "predict" / f"{vr['video_key']}_{tag}.jpg"
    montage(imgs, caps, out, cols=6, title=f"{vr['video_name']} at {t / 3600:.2f} h - latest scored crops")
    line = " | ".join(f"{aid}: " + " ".join(f"{s[:5]} {100 * c / max(1, sum(running[aid].values())):.0f}%"
                                            for s, c in running[aid].items() if c) for aid in running)
    print(f"  [checkpoint {t / 3600:.2f} h] {line}\n  contact sheet: {out}", flush=True)


# =========================================================================================
# Step 7: merged per-animal results, transitions, plots
# =========================================================================================
def find_transitions(df, interval, min_run):
    """Curling <-> Non-curling transitions of one animal (rows sorted by time).
    A posture counts as a state when it lasts >= min_run intervals. Between two states the
    intervals may be Intermediate (counted as transition time), Unknown / No millipede, or a
    gap between videos (flagged)."""
    out = []
    if df.empty:
        return out
    lab = df["label"].tolist()
    t0 = pd.to_datetime(df["start_datetime"]).tolist()
    t1 = pd.to_datetime(df["end_datetime"]).tolist()
    ts = pd.to_datetime(df["sample_datetime"]).tolist()     # the frame that was actually scored
    gap = [False] + [(t0[i] - t1[i - 1]).total_seconds() > 1.5 * interval for i in range(1, len(df))]
    runs, i = [], 0
    while i < len(lab):                                # runs of equal labels without gaps
        j = i
        while j + 1 < len(lab) and lab[j + 1] == lab[i] and not gap[j + 1]:
            j += 1
        runs.append((lab[i], i, j))
        i = j + 1
    prev = None
    between = dict(inter=0.0, unk=0.0, nomil=0.0, short=0, gap=False)
    for lb, i, j in runs:
        if gap[i]:
            between["gap"] = True
        dur = (t1[j] - t0[i]).total_seconds()
        if lb in POSTURE and (j - i + 1) >= min_run:
            if prev is not None and prev[0] != lb:
                pe, ns = ts[prev[2]], ts[i]       # last / first scored frame of the two states
                flag = "video_gap" if between["gap"] else ("unscored_between" if between["unk"] + between["nomil"] > 0 else "ok")
                out.append(dict(
                    direction="noncurl_to_curl" if lb == "Curling" else "curl_to_noncurl",
                    from_state=prev[0], to_state=lb,
                    last_in_previous=fmt_dt(np.datetime64(pe, "ms")), first_in_new=fmt_dt(np.datetime64(ns, "ms")),
                    transition_time=fmt_dt(np.datetime64(pe + (ns - pe) / 2, "ms")),
                    uncertainty_s=round((ns - pe).total_seconds(), 1),
                    intermediate_s=round(between["inter"], 1), unknown_s=round(between["unk"], 1),
                    no_millipede_s=round(between["nomil"], 1), short_runs_between=between["short"],
                    previous_state_s=round((t1[prev[2]] - t0[prev[1]]).total_seconds(), 1),
                    video_name=df["video_name"].iloc[i], flag=flag))
            prev = (lb, i, j)
            between = dict(inter=0.0, unk=0.0, nomil=0.0, short=0, gap=False)
        else:
            if lb == "Intermediate":
                between["inter"] += dur
            elif lb == UNKNOWN:
                between["unk"] += dur
            elif lb == "No millipede":
                between["nomil"] += dur
            else:
                between["short"] += 1          # posture too short to count as a state
    return out


def cmd_report(prj, a=None):
    prj.require()
    parts = sorted(prj.parts_dir.glob("*.csv"))
    if not parts:
        print("No predictions yet.")
        return
    df = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in parts], ignore_index=True)
    df = df[df["label"] != ""]
    for c in ("start_s", "end_s", "sample_s"):
        df[c] = df[c].astype(float)
    df["_t"] = pd.to_datetime(df["start_datetime"])
    df = df.sort_values(["id", "_t"]).reset_index(drop=True)
    interval = prj.s("interval_s")
    min_run = (a.min_run if a is not None and getattr(a, "min_run", None) else prj.s("min_run"))
    prj.pred_dir.mkdir(parents=True, exist_ok=True)
    all_tr, summ = [], []
    for aid, g in df.groupby("id", sort=False):
        g = g.copy()
        g["duration_s"] = (pd.to_datetime(g["end_datetime"]) - g["_t"]).dt.total_seconds()
        g["gap_before_s"] = (g["_t"] - pd.to_datetime(g["end_datetime"]).shift()).dt.total_seconds().round(1)
        cols = PRED_FIELDS + ["duration_s", "gap_before_s"]
        g[cols].to_csv(prj.pred_dir / f"{aid}_prediction.csv", index=False)
        tr = find_transitions(g, interval, min_run)
        trdf = pd.DataFrame(tr, columns=["direction", "from_state", "to_state", "last_in_previous", "first_in_new",
                                         "transition_time", "uncertainty_s", "intermediate_s", "unknown_s",
                                         "no_millipede_s", "short_runs_between", "previous_state_s",
                                         "video_name", "flag"])
        trdf.insert(0, "id", aid)
        trdf.to_csv(prj.pred_dir / f"{aid}_transitions.csv", index=False)
        all_tr.append(trdf)
        for vname, gv in list(g.groupby("video_name", sort=False)) + [("ALL", g)]:
            tot = gv["duration_s"].sum()
            r = dict(id=aid, video_name=vname, start=gv["start_datetime"].iloc[0], end=gv["end_datetime"].iloc[-1],
                     scored_h=round(tot / 3600, 3))
            for s in STATES:
                sec = gv.loc[gv["label"] == s, "duration_s"].sum()
                r[f"{s}_h"] = round(sec / 3600, 3)
                r[f"{s}_%"] = round(100 * sec / tot, 2) if tot else ""
            post = sum(gv.loc[gv["label"] == s, "duration_s"].sum() for s in POSTURE)
            r["Curling_%_of_posture"] = round(100 * gv.loc[gv["label"] == "Curling", "duration_s"].sum() / post, 2) if post else ""
            tv = trdf if vname == "ALL" else trdf[trdf["video_name"] == vname]
            r["n_noncurl_to_curl"] = int((tv["direction"] == "noncurl_to_curl").sum())
            r["n_curl_to_noncurl"] = int((tv["direction"] == "curl_to_noncurl").sum())
            summ.append(r)
    pd.concat(all_tr, ignore_index=True).to_csv(prj.pred_dir / "ALL_transitions.csv", index=False)
    pd.DataFrame(summ).to_csv(prj.pred_dir / "summary.csv", index=False)
    hourly = hourly_table(df)
    hourly.to_csv(prj.pred_dir / "hourly_proportions.csv", index=False)
    make_plots(prj, df, pd.concat(all_tr, ignore_index=True), hourly)
    print(f"\nMerged results in {prj.pred_dir}:")
    for aid in prj.ids:
        if (prj.pred_dir / f"{aid}_prediction.csv").exists():
            print(f"  {aid}_prediction.csv   {aid}_transitions.csv")
    print("  summary.csv  hourly_proportions.csv  ALL_transitions.csv\nPlots in", prj.plots_dir)


def hourly_table(df):
    d = df.copy()
    d["dur"] = (pd.to_datetime(d["end_datetime"]) - d["_t"]).dt.total_seconds()
    d["hour"] = d["_t"].dt.floor("h")
    t = d.pivot_table(index=["id", "hour"], columns="label", values="dur", aggfunc="sum", fill_value=0)
    t = t.reindex(columns=STATES, fill_value=0)
    tot = t.sum(axis=1)
    out = (100 * t.div(tot, axis=0)).round(2)
    out.columns = [f"{c}_%" for c in out.columns]
    out["scored_min"] = (tot / 60).round(1)
    return out.reset_index()


def make_plots(prj, df, tr, hourly):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    prj.plots_dir.mkdir(parents=True, exist_ok=True)
    ids = [i for i in prj.ids if i in set(df["id"])]
    # timeline per animal (all videos), transitions marked
    fig, axs = plt.subplots(len(ids), 1, figsize=(15, 1.3 * len(ids) + 1.2), squeeze=False, sharex=True)
    for ax, aid in zip(axs[:, 0], ids):
        g = df[df["id"] == aid]
        t0 = mdates.date2num(g["_t"].dt.to_pydatetime())
        t1 = mdates.date2num(pd.to_datetime(g["end_datetime"]).dt.to_pydatetime())
        for s in STATES:
            m = (g["label"] == s).to_numpy()
            if m.any():
                ax.broken_barh(list(zip(t0[m], (t1 - t0)[m])), (0, 1), facecolors=COLORS[s], lw=0)
        tg = tr[tr["id"] == aid] if len(tr) else tr
        for _, r in tg.iterrows():
            x = mdates.date2num(pd.Timestamp(r["transition_time"]).to_pydatetime())
            gap = r["flag"] != "ok"                      # hollow marker: video gap / unscored between
            ax.plot(x, 1.12, "v" if r["direction"] == "noncurl_to_curl" else "^", color=COLORS[r["to_state"]],
                    mfc="none" if gap else COLORS[r["to_state"]], ms=5, clip_on=False)
        ax.set_ylim(0, 1.25); ax.set_yticks([]); ax.set_ylabel(aid, rotation=0, ha="right", va="center")
    loc = mdates.AutoDateLocator(minticks=4, maxticks=12)
    axs[-1, 0].xaxis.set_major_locator(loc)
    axs[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.legend(handles=[Patch(color=COLORS[s], label=s) for s in STATES], ncol=len(STATES), loc="upper center")
    axs[0, 0].set_title("Posture over time (v = Non-curl->Curl, ^ = Curl->Non-curl; hollow = across a gap "
                        "or unscored frames)", pad=22, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(prj.plots_dir / "timeline_all.png", dpi=130)
    plt.close(fig)
    # hourly proportions per animal
    fig, axs = plt.subplots(len(ids), 1, figsize=(15, 2.0 * len(ids) + 1), squeeze=False, sharex=True)
    for ax, aid in zip(axs[:, 0], ids):
        h = hourly[hourly["id"] == aid]
        x = mdates.date2num(pd.to_datetime(h["hour"]).dt.to_pydatetime())
        bottom = np.zeros(len(h))
        for s in STATES:
            v = h[f"{s}_%"].to_numpy(float)
            ax.bar(x, v, width=1 / 24 * 0.95, bottom=bottom, color=COLORS[s], align="edge", lw=0)
            bottom += v
        ax.set_ylim(0, 100); ax.set_ylabel(f"{aid}\n%")
    axs[-1, 0].xaxis.set_major_locator(loc)
    axs[-1, 0].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    fig.legend(handles=[Patch(color=COLORS[s], label=s) for s in STATES], ncol=len(STATES), loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(prj.plots_dir / "hourly_proportions.png", dpi=130)
    plt.close(fig)


# =========================================================================================
# Step 8: review (spot-check predictions on new videos)
# =========================================================================================
def cmd_review(prj, a):
    prj.require()
    parts = sorted(prj.parts_dir.glob("*.csv"))
    if not parts:
        sys.exit("No predictions to review.")
    df = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in parts], ignore_index=True)
    df = df[df["label"] != ""]
    if a.video_name:
        df = df[df["video_name"].str.contains(a.video_name, regex=False)]
    rng = np.random.default_rng(a.seed)
    pick = pd.concat([g.sample(min(len(g), a.per_class), random_state=int(rng.integers(1e9)))
                      for _, g in df.groupby("label")], ignore_index=True)
    vids = prj.videos()
    rows = prj.labels()
    known = {r["sample_id"] for r in rows}
    todo = []
    for key, g in pick.groupby("video_key"):
        vr = vids.get(key)
        if vr is None or not Path(vr["video_path"]).exists():
            print(f"Video for {key} not found - skipped.")
            continue
        frames = {int(f) for f in g["frame"]}
        got = {f: fr for f, fr in read_frames(vr["video_path"], frames, "review frames", every_pct=25)}
        for _, r in g.iterrows():
            f = int(r["frame"]); fr = got.get(f)
            sid = f"{key}_f{f:07d}_{r['id']}"
            if fr is None or sid in known:
                continue
            an = next(x for x in prj.cfg["animals"] if x["id"] == r["id"])
            small = reduce_crop(fr[an["y"]:an["y"] + an["h"], an["x"]:an["x"] + an["w"]], prj.s("image_max_side"), 100)
            stamp = r["sample_datetime"].replace(":", "-").replace(" ", "_").replace(".", "-")
            rel = f"samples/{r['id']}/{r['id']}_{stamp}_f{f:07d}_review.jpg"
            imwrite_jpg(prj.dir / rel, small, prj.s("jpeg_quality"))
            todo.append(dict(sample_id=sid, id=r["id"], video_key=key, video_name=r["video_name"], frame=f,
                             time_s=r["sample_s"], datetime=r["sample_datetime"], label="", source="review",
                             labeled_at="", image=rel, _pred=r["label"]))
    random.Random(a.seed).shuffle(todo)
    print(f"{len(todo)} predictions to check (the prediction is NOT shown, to avoid bias).")
    rows += todo
    label_ui(prj, todo, rows, "review", on_save=lambda: prj.save_labels(rows))
    prj.save_labels(rows)
    done = [r for r in todo if r["label"] in CLASSES]
    if not done:
        return
    cmp_ = pd.DataFrame([dict(id=r["id"], video_name=r["video_name"], datetime=r["datetime"],
                              predicted=r["_pred"], manual=r["label"]) for r in done])
    prj.qc_dir.mkdir(parents=True, exist_ok=True)
    out = prj.qc_dir / f"review_{dt.datetime.now():%Y%m%d_%H%M}.csv"
    cmp_.to_csv(out, index=False)
    scored = cmp_[cmp_["predicted"] != UNKNOWN]
    print("\nReview: predicted (rows) vs manual (columns)\n" + pd.crosstab(cmp_["predicted"], cmp_["manual"]).to_string())
    if len(scored):
        print(f"agreement on confident predictions: {(scored['predicted'] == scored['manual']).mean():.1%} (n={len(scored)})")
    print(f"Saved: {out}. The checked photos were added to labels.csv (source=review): "
          "run 'train' again to include them.")


# =========================================================================================
# CLI / menu
# =========================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=str(DEFAULT_PROJECT), help="project folder (default: beside this script)")
    sp = p.add_subparsers(dest="cmd")
    s = sp.add_parser("setup"); s.add_argument("--video"); s.add_argument("--animals", type=int)
    s.add_argument("--prefix", help="ID prefix, e.g. millipede -> millipede1..N"); s.add_argument("--force", action="store_true")
    s.add_argument("--recording-start")
    s = sp.add_parser("sample"); s.add_argument("--video", nargs="+"); s.add_argument("--per-hour", type=float)
    s.add_argument("--seed", type=int, default=42); s.add_argument("--recording-start")
    s = sp.add_parser("label"); s.add_argument("--seed", type=int, default=1); s.add_argument("--relabel", choices=CLASSES)
    sp.add_parser("check")
    s = sp.add_parser("train"); s.add_argument("--seed", type=int, default=42); s.add_argument("--device", default="auto")
    s = sp.add_parser("predict"); s.add_argument("--video", nargs="+"); s.add_argument("--interval", type=float)
    s.add_argument("--threshold", type=float); s.add_argument("--device", default="auto")
    s.add_argument("--overwrite", action="store_true"); s.add_argument("--recording-start"); s.add_argument("--min-run", type=int)
    s = sp.add_parser("review"); s.add_argument("--per-class", type=int, default=10); s.add_argument("--video-name")
    s.add_argument("--seed", type=int, default=7)
    s = sp.add_parser("report"); s.add_argument("--min-run", type=int)
    a = p.parse_args()
    prj = Project(a.project)
    if a.cmd is None:                                    # menu for double-click use
        steps = ["setup", "sample", "label", "check", "train", "predict", "review", "report"]
        k = ask_int("CURL classifier (claude)", "\n".join(f"{i + 1} = {s}" for i, s in enumerate(steps))
                    + f"\n\nproject: {prj.dir}", 1, 1, len(steps))
        if not k:
            return
        a = p.parse_args(["--project", a.project, steps[k - 1]])
    print(f"=== curl_classifier_claude {VERSION} | {a.cmd} | project: {prj.dir}")
    {"setup": cmd_setup, "sample": cmd_sample, "label": cmd_label, "check": cmd_check, "train": cmd_train,
     "predict": cmd_predict, "review": cmd_review, "report": cmd_report}[a.cmd](prj, a)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Everything done so far is saved in the project folder.")
