"""Settings of the millipede arousal-threshold pipeline. This is the ONLY file to edit.

The paths below are those of the lab computer: point DATA_DIR to your videos.
"""
from pathlib import Path

# ------------------------------------------------------------------ paths
DATA_DIR = Path(r"C:\Users\i-enb\Documents\Cajal_Anais")   # folder with the videos
VIDEO_GLOB = "*_Top.avi"                                      # which videos to use
OUT_DIR = Path(__file__).resolve().parents[1] / "results"    # all outputs, one folder per step
WORKERS = 4                     # videos / stimuli processed in parallel (use 2 if the PC struggles)

DIR_LED = OUT_DIR / "1_led"
DIR_ONSETS = OUT_DIR / "2_onsets"
DIR_ROIS = OUT_DIR / "3_rois"
DIR_PIXELS = OUT_DIR / "4_pixel_change"
DIR_RESPONSES = OUT_DIR / "6_responses"
DIR_VIDEOS = OUT_DIR / "5_motion_videos"
DIR_STATES = OUT_DIR / "7_states"
DIR_FINAL = OUT_DIR / "final"

# ------------------------------------------------------------------ sequences
# Times when the set-up moved (YYYY-MM-DD_HH-MM-SS). Each video is split there into "sequences";
# the LED ROI (step 1) and the animal ROIs (step 3) are drawn by hand once per sequence.
SPLITS = ["2026-11-25_10-18-00", "2026-11-27_13-10-00"]

# ------------------------------------------------------------------ step 1: LED brightness curve
LED_STEP = 1                    # read 1 frame out of N (1 = all; a flash lasts ~0.5 s = 7 frames)

# ------------------------------------------------------------------ step 2: stimulus onsets
ONSETS = dict(
    baseline_window=3,  # s, baseline = running median of the LED brightness
    noise_window=60,    # s, local noise (robust SD)
    k=8,                # threshold = k x local noise ...
    min_amplitude=3,    # ... and at least this amplitude (grey levels)
    min_duration=0.2,   # s, accepted flash duration
    max_duration=1.5,
    min_snr=10,         # signal / noise below this -> "doubtful"
    period=3600,        # s, expected interval between stimuli (0 = no check)
    tolerance=30,       # s, allowed deviation from a multiple of the period
)
KEEP_DOUBTFUL = False           # also analyse the stimuli flagged "doubtful"

# ------------------------------------------------------------------ step 3: animal ROIs
# Animal x time periods left out of every analysis (times YYYY-MM-DD_HH-MM-SS):
EXCLUDE = [
    # roi1 escaped from its box during the night of 25-26/11 (not visible at stimuli 41 to 51)
    {"roi": "roi1", "start": "2026-11-25_22-00-00", "end": "2026-11-26_09-30-00", "reason": "escaped"},
]

# ------------------------------------------------------------------ step 4: pixel change
# Method of pixel_change.ipynb (github.com/Nomnomnoma/CajalL2026_lulu):
LAG = 2.0                       # s, the frame at t is compared with the frame at t - LAG
DIFF_THRESHOLD = 12             # grey levels; a pixel counts in changed_px above this change
SCALE = 0.5                     # frames downscaled (1920x1080 -> 960x540) before comparison
BLUR = 3                        # Gaussian blur against compression noise
BEFORE, AFTER = 30, 30          # s, window around each stimulus
STEPS = [0.5, 2.0]              # s, sampling intervals: 0.5 s for the classification (latency),
                                # 2 s (= LAG: consecutive windows tile time) for the figures
CURVE_WINDOW = (-20, 20)        # s, part of the window shown in the changed_px curves (the data keep -30..+30 s)
CURVE_YSCALE = "symlog"         # "symlog": linear up to MOVE_THRESHOLD, then logarithmic (small and large
                                # movements both visible); "linear": plain scale, cut at the 99th percentile

# ------------------------------------------------------------------ steps 6 and 7: analysis
ANALYSIS_STEP = 0.5             # s, sampling interval used to classify responses and states
FIGURE_STEP = 2.0               # s, sampling interval of the per-stimulus figures (final folder)
MOVE_THRESHOLD = 100            # pixels: the animal moves if changed_px > this
REST = 8                        # s, baseline window before the stimulus (covers -10..0 s with the 2 s lag)
RESPONSE = 5                    # s, response window after the stimulus
RESPONSE_RATIO = 3              # response (animal still before) = changed_px > MOVE_THRESHOLD AND >= this x the max before
CONTROL = -20                   # s, "sham stimulus": same computation where there is no stimulus
DAY = ("06:45", "18:45")        # room lights on
