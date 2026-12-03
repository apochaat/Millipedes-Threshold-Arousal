# Arousal threshold in millipedes

Video analysis of an arousal-threshold experiment in millipedes. The animals are filmed from above
(12 h AVI files, 1920x1080, ~15 fps, infrared). Every hour a stimulus (a ~0.5 s vibration) is
delivered together with an LED that is visible in the video. The pipeline:

1. finds every stimulus from the LED;
2. measures the movement of each animal around it;
3. classifies each stimulus as response / no response, by day and by night, against a sham-stimulus
   control;
4. describes the state of each animal (moving, or still and curled / intermediate / non curled,
   posture scored by an image classifier trained on hand labels; direction of coiling);
5. assembles a final folder with every step, the results and an Excel sheet for manual scoring.

## Pipeline

| step | module | what | output (`results/`) | time |
|---|---|---|---|---|
| – | `config.py` | **all settings** (video folder, set-up moves, thresholds, windows, day hours, exclusions) | – | – |
| – | `common.py` | shared tools: videos, true frame rate, preprocessing, day / night, exclusions | – | – |
| 1 | `step1_led.py` | mean grey level of the LED ROI, every frame, absolute time | `1_led/` | ~25 min per 12 h video (one process), once |
| 2 | `step2_onsets.py` | stimulus onsets / offsets (half-height crossings), quality flag | `2_onsets/onsets.csv` | seconds |
| 3 | `step3_rois.py` | one ROI per animal, drawn once per video (or per piece of video) | `3_rois/rois.json` | a few clicks |
| 4 | `step4_pixel_change.py` | pixel change in each ROI, -30..+30 s around each stimulus | `4_pixel_change/` | ~15 s per stimulus |
| 5 | `step5_motion_videos.py` | one clip per stimulus, moving pixels in red (visual check of step 4) | `5_motion_videos/` | ~5 s per stimulus |
| 6 | `step6_responses.py` | response / no response, latency, day vs night, sham control, paired test | `6_responses/` | seconds |
| 7 | `step7_states.py` + `posture_classifier.py` | state of each animal (posture: image classifier trained on hand labels), by hour, day vs night, tests | `7_states/` | ~4 s per stimulus, cached; labelling by hand |
| 8 | `step8_final_folder.py` | final folder: every step, per-stimulus figures, results, manual-scoring sheet | `final/` | a few minutes |

Run everything with **`arousal_pipeline.ipynb`**. It has one section per step, each followed by
quality checks (`OK` / `WARNING` lines and figures). Every step can also run from a terminal, which
is safer for the long steps:

```
python src/step1_led.py
python src/step2_onsets.py
python src/step3_rois.py
python src/step4_pixel_change.py
python src/step5_motion_videos.py
python src/step6_responses.py
python src/step7_states.py
python src/step8_final_folder.py
```

## The steps in detail

Each step reads the outputs of the previous ones from `results/`. Every setting named below is in
`src/config.py`. Each section of the notebook ends with the checks listed here.

### 0. Videos (`common.py`)

The videos of `DATA_DIR` matching `VIDEO_GLOB` are listed and sorted by the start time written in
their file name. The camera actually records at ~15.006 fps, not the 15 fps written in the file.
Without a correction, times would drift by ~5 s over 12 h. When one video is directly followed by
another, the true frame rate is therefore taken as number of frames / time between the two starts.
Every time in the pipeline is an absolute clock time computed with this rate.

*Check:* all videos have the same resolution, and consecutive videos follow each other with no gap.

### 1. LED brightness (`step1_led.py`)

You first draw a rectangle around the stimulus LED by hand, once per *sequence*. A sequence is a
video, or a piece of a video when the set-up moved: give the times it moved in `SPLITS`. Drawing is
done in two moves: a rough area on the whole frame, then the LED itself on a zoom of that area. The
rectangles are saved in `led_rois.json` and reused; `--redraw` draws them all again.

Each video is then read once from start to end. For every frame, the mean grey level inside the
rectangle is recorded with its absolute time. To go fast, the frames are not converted to colour:
the luma plane is read directly and rescaled (grey = a × Y + b, with a and b fitted on a few frames
of each video), which gives the same values as the colour conversion. This is the slow step,
several videos in parallel. A video is written to its CSV only once it is complete, and videos
already done are skipped.

*Check:* the LED rectangle frames the LED in every sequence, every video is read to ~100 %, and the
curve shows one thin peak per hour.
*Outputs:* `1_led/led_rois.json`, `1_led/<video>.csv`, `1_led/led_all.csv`.

### 2. Stimulus onsets (`step2_onsets.py`)

The stimuli are detected on the step-1 curve, without reading the videos again:

1. baseline = running median of the brightness over 3 s, which follows slow light changes but
   not a 0.5 s flash;
2. signal = brightness − baseline; local noise = robust SD over 60 s;
3. a flash is a signal above both `k` × noise and `min_amplitude`;
4. onset and offset = the times the signal crosses half the flash amplitude, going up and going
   down. These times are interpolated between frames, so they are more precise than one frame
   (67 ms).

Each flash is then marked "ok" or "doubtful", with the reason. A flash is doubtful if its
signal/noise is low, its duration is unusual, the light level differs before and after, other
flashes are close to it, or it is off the hourly schedule. Within a burst of test flashes, only the
one closest to the schedule is kept. Only "ok" stimuli are analysed (`KEEP_DOUBTFUL`).

*Check:* ~12 stimuli per 12 h video, durations ~0.5 s, intervals ~3600 s, and in the gallery each
flash is a clean step with onset and offset at mid-height.
*Output:* `2_onsets/onsets.csv`, with onset / offset clock time, duration, amplitude, quality and
reason.

### 3. Animal ROIs (`step3_rois.py`)

One rectangle per animal box is drawn by hand on a frame taken 5 s before the first stimulus of
each sequence (the same sequences as for the LED, `SPLITS`). The boxes must always be drawn in the same order, so that roi1 is the same animal
everywhere.

*Check:* each rectangle contains one whole box. `check_order` also flags any ROI whose position
jumps between sequences, which would mean two ROIs were swapped.
*Outputs:* `3_rois/rois.json`, `3_rois/rois.png`.

### 4. Pixel change (`step4_pixel_change.py`)

This step measures how much each animal moves from -30 s to +30 s around each stimulus. The method
is that of
[pixel_change.ipynb](https://github.com/Nomnomnoma/CajalL2026_lulu/blob/main/pixel_change.ipynb):

- frames are downscaled to 960x540 and blurred (3x3) against compression noise;
- each sample compares the frame at *t* with the frame at *t* − 2 s (`LAG`), so slow movements add
  up over 2 s while noise does not;
- the median change of the ROI is subtracted, which removes the LED flash and uniform lighting changes;
- **changed_px** = number of pixels that changed by more than 12 grey levels (`DIFF_THRESHOLD`);
  **mean_diff** = mean absolute change.

A still animal gives `changed_px = 0`. A value at *t* covers *t* − 2 s .. *t*, so a movement that
starts at the stimulus shows from 0 to ~2.5 s. Samples are taken every 0.5 s, for the
classification and the latency, and every 2 s, for the figures (2 s = the lag, so consecutive
windows tile time) (`STEPS`).

*Check:* on an example, the counted pixels are on the animal. When the animal is still, changed_px is exactly 0 in
many samples. The mean just after the onset is not higher than before, so the LED flash is not
counted as movement.
*Outputs:* `4_pixel_change/samples_<step>.csv` (one row per stimulus × animal × time),
`means_<step>.csv`, mean curves. The curves show `CURVE_WINDOW` (-20..+20 s by default, the
data keep -30..+30 s) on a `CURVE_YSCALE` scale: `symlog` is linear from 0 to the movement
threshold (100, dotted line) and logarithmic above, so a still animal, a small movement and a large
one are all readable; `linear` cuts at the 99th percentile. `python src/step4_pixel_change.py
--figures` redraws them in seconds without reading the videos, and in the notebook
`fig_mean_curves(px, window=(-10, 10), yscale="linear", ymax=2000)` tries other settings.

### 5. Motion videos (`step5_motion_videos.py`)

This step makes one clip per stimulus, from -30 s to +30 s, played in real time. The pixels counted
in changed_px are shown in red, with the ROIs, the changed_px value of each ROI, the time from the
stimulus, and a STIMULUS banner while the LED is on. It is the visual check of step 4: what is
counted as movement can be seen directly. The clips are also what you watch for manual scoring.

*Output:* `5_motion_videos/stim_XX_<date>_<time>.mp4`, with the stimulus at 0:30.

### 6. Responses (`step6_responses.py`)

For every animal and every stimulus:

- *baseline*: the maximum of `changed_px` in the 10 s before the stimulus (`REST` = 8 s of
  samples, each covering the 2 s before it);
- *active before*: baseline > `MOVE_THRESHOLD` (100). The animal was already moving, so already
  awake: whether the stimulus wakes it up cannot be asked. Not judged, left out of the percentages;
- *response*: the animal was still before, and within `RESPONSE` (5 s) after the stimulus at
  least one sample has `changed_px > MOVE_THRESHOLD` **and** at least `RESPONSE_RATIO` (3) times
  the baseline. The latency is the first such sample. *No response*: otherwise.
- `ratio` = peak after / baseline is saved for every animal × stimulus, so the size of the
  reaction can be read, not only yes / no.

Why the ratio: "still" allows small movements below 100 pixels (antennae, head). Without the
ratio, an animal at 77 pixels before that reaches 123 after counts as woken up although it barely
changed. With it, the animal must move clearly more than it did just before. The former rule (no
ratio) is still computed in the sensitivity table.

**Control**: exactly the same rule is applied around a sham stimulus 20 s before the real one
(`CONTROL`), where nothing happens. This gives the chance that a still animal starts moving on
its own. Stimulus and sham are compared with an exact McNemar test, paired by animal and hour.
The step also gives the smallest effect the data could have detected (power), and the % response
for several thresholds and windows (sensitivity).

*Check:* the conclusion does not depend on the rule, threshold or window chosen (sensitivity
table: former rule and ratios 2, 3, 5 × thresholds × windows, with the McNemar p of each).
*Outputs:* `6_responses/classification.csv`, `summary.csv`, `stats.csv`, `stats_power.txt`, and
figures (grid, percentages, % moving after the stimulus vs after the sham).

### 7. States (`step7_states.py`, `posture_classifier.py`)

This step describes what each animal is doing around each stimulus: is it moving, and if not, what
shape is its body in. The states are named only from what is seen (*moving*, *curled*,
*intermediate*, *non curled*, *no millipede*). They are deliberately **not** called "awake" or
"asleep" / "rest": whether a still, curled animal is asleep is what the experiment tries to show,
so it cannot be part of the labels.

**1. Time points.** For every stimulus × animal, one frame is taken at -1 s (just before the
stimulus), at +30 s, and every 5 s from -30 s to +30 s (`TIMELINE_STEP`). Each frame is cropped to
the animal's ROI (step 3) and halved in size (`POSTURE_SCALE`). The crops are cached
(`7_states/cache.pkl`): about 14 crops × 3 animals × 138 stimuli.

**2. Posture: trained image classifier** (`posture_classifier.py`). The posture is scored by hand
on a set of crops, and a classifier learns to reproduce these hand scores. Criteria:

| posture | what is seen |
|---|---|
| curled | tight coil: a small gap is allowed, but the head **and** the tail touch the body |
| intermediate | coiled at the head, but the tail is not (fully) coiled |
| non curled | straight, U or S shape, or a loose coil (not tight at all) |
| no millipede | animal absent (shelter, out of the frame) |

The method is the one of `curl_classifier_claude.py` (copied in `src/` and used as a library),
applied to the crops of step 7:

- each crop is reduced like the classifier's photos (at most 256 px, JPEG quality 80);
- it is described by 576 numbers given by a neural network already trained on everyday photos
  (MobileNetV3-Small, ImageNet; frozen, it is not retrained). The description is averaged over 4
  rotations of the image (0, 90, 180, 270°), so it does not depend on the orientation of the animal;
- a logistic regression learns the hand labels from these descriptions;
- the accuracy is estimated by cross-validation in which **all the crops of one stimulus are held
  out together**: crops of the same stimulus a few seconds apart are near copies, and splitting
  them between training and test would overestimate the accuracy;
- a crop whose most likely class has a probability below 0.6 (`THRESHOLD`) is `unknown`.

Workflow (environment with `torch`, `torchvision`, `scikit-learn`):

```bash
python src/step7_states.py                                 # first run: reads the videos -> cache.pkl
python src/posture_classifier.py import-scores --seed 2   # blind posture-check sheets -> labels
python src/posture_classifier.py label --n 100            # label more crops (keys 1-4)
python src/posture_classifier.py train                    # accuracy, confusion matrix, model
python src/posture_classifier.py label --n 50 --uncertain # crops the model is least sure about
python src/posture_classifier.py train
python src/step7_states.py                                 # uses the model (predictions cached)
```

`label` opens the labelling window of the classifier (1 Curl, 2 Non-curl, 3 Intermediate, 4 No
millipede, SPACE skip, B undo, ESC stop; saved after every answer). `--uncertain` picks the crops
with the lowest top probability, which is the most useful labelling once a first model exists.
Without a trained model, step 7 falls back on the compactness of the segmented animal (see 3),
a rougher method (60 % agreement with the hand scores).

**3. Size of the animal** (`dark_mask`, `segment`, `shape_of`). The animal is also segmented (dark
on the lighter floor) to measure its size:

- *dark pixels:* the crop is blurred and thresholded automatically (Otsu, bright reflections
  clipped at 150, threshold kept between 95 and 118 grey levels);
- *border:* the ROIs are drawn inside the box walls, so only a thin border (3 % of the ROI) is
  removed. (`USE_WALL_MASK = True` also removes pixels dark in ≥ 70 % of the frames near the ROI
  edge, for ROIs that include the walls; it can also erase an animal resting at the same place for
  hours, which is why it is off);
- *cleaning:* an opening (~19 px) removes cables, legs and antennae; a closing (~9 px) fills holes;
  the animal is the largest dark object left;
- `diameter_px`: diameter of the smallest circle containing the body, also in mm (`diameter_mm`,
  0.27 mm per pixel on the floor of the boxes, ±10 %); for a curled animal, the diameter of the coil;
- `compactness` = body area / area of that circle (only used without a trained classifier:
  curled ≥ 0.55, intermediate ≥ 0.30, otherwise non curled);
- `touches_edge`: the body touches the ROI edge (it may be cut).

**4. State.** Movement is measured exactly as in step 4: each frame is compared with the frame
2 s before, and `changed_px` counts the pixels that changed by more than 12 grey levels, every
0.5 s. The animal is *moving* when `changed_px > MOVE_THRESHOLD` (100) at least once in the window:

- state **before** the stimulus: window -10..0 s, posture at -1 s;
- state **after** the stimulus: window 0..+30 s, posture at +30 s;
- timeline: the 5 s before each time point.

The state is `moving` if the animal moved in the window, otherwise its posture (`curled`,
`intermediate`, `non curled`, `no millipede` or `unknown`). The table also gives the time of the
first movement after the stimulus and the response label of step 6.

**5. Day vs night** (`state_stats`). Two measures are compared:

- % moving (moving vs still; "no millipede" and "unknown" left out);
- among still animals, % curled (curled vs intermediate or non curled).

The state of an animal at one hour is not independent of its state an hour before, so single
stimuli cannot be the unit of the test. The unit is the **day / night cycle**: a day (06:45–18:45,
`DAY`) and the night that follows. For each animal and each complete cycle, the difference
% night − % day is computed. The test is an exact sign-flip randomisation: if night and day did
not differ, swapping them within any cycle would be as likely, so the observed mean difference is
compared with the means of all 2ⁿ sign combinations. With 4 cycles per animal the smallest possible
p is 2/2⁴ = 0.125: one animal alone can never be significant, only the pooled test (all animals'
cycles) can. Fisher's exact test on all stimuli is also given for comparison, but it wrongly
assumes the stimuli are independent. `peak_hour` (a 24 h cosinor logistic fit) is descriptive
only.

`--figures` redoes only the statistics and figures from `states.csv`, in seconds.

*Check:* `7_states/posture_classifier/model/training_report.txt` and `confusion_matrix.png`
(cross-validated accuracy), `qc/cv_errors.jpg` (crops the model gets wrong: sometimes a labelling
mistake), `qc/predictions_<class>.jpg` (random crops of each predicted class).
*Blind manual check:* `python src/posture_check.py make --seed 3` saves 60 animal × stimulus
images (at -1 s, about as many of each automatic class, no label) and a sheet to fill in
(`results/posture_check/`); `python src/posture_check.py compare --seed 3` gives the agreement,
Cohen's kappa and the confusion table. A scored sheet can then be added to the training labels
(`import-scores`), but only after it has been used as an independent check.
*Outputs:* `7_states/states.csv` (before / after per stimulus × animal), `states_timeline.csv`
(every 5 s), `states_summary.csv`, `states_stats_<before|after>.csv`, figures by hour, day vs
night, and over the whole recording; all tables also in `states.xlsx`; `posture_classifier/`
(labels, model, predictions).

**6. Coil direction** (`coil_direction.py`). Do the coiled animals prefer coiling clockwise or
counterclockwise, and does it change with the time of day? Definition, seen from above as in the
video: follow the body **from the head (centre of the coil) to the tail (outside)**; it turns
clockwise or counterclockwise on the screen. Only animals classified curled or intermediate are
scored.

A purely geometric measure (the outer radius of the coil jumps at the end of the outer turn) was
tried and rejected: the animals are often cut by the ROI edge or touch a leaf, and the outline then
no longer follows the spiral. The direction is therefore learnt from hand labels, like the posture,
with one addition: **a mirrored image has the opposite direction**. So every hand label also gives a
mirrored training example with the opposite label, and the prediction averages p(clockwise | image)
and p(counterclockwise | mirrored image), which makes it exactly symmetric (no built-in preference
for one direction). Cross-validation holds out all crops of a stimulus together; a prediction with
p between 0.3 and 0.7 is `unclear`.

```bash
python src/coil_direction.py label --n 100     # keys 1 clockwise, 2 counterclockwise, 3 unclear
python src/coil_direction.py train             # cross-validated accuracy
python src/coil_direction.py predict
python src/coil_direction.py analyse
```

Analysis (one observation per stimulus × animal, at -1 s, animal still and coiled):

- per animal, % clockwise. Successive stimuli of one animal are not independent (an animal often
  stays coiled the same way for hours), so the preference test counts **bouts** (runs of successive
  observations with the same direction): exact binomial test of the bouts' directions against 50 %;
  `n_switches` = number of direction changes;
- day vs night: % clockwise per day / night cycle, exact sign-flip test as above;
- figures: `coil_timeline.png` (direction of each animal at every stimulus over the recording) and
  `coil_by_hour.png` (% clockwise by hour of the day).

*Check:* `coil_direction/model/training_report.txt` (if the cross-validated accuracy is not well
above 50 %, the image descriptions do not capture the direction and the predictions must not be
used), `qc/predictions_<direction>.jpg`.
*Outputs:* `7_states/coil_direction/`: `coil_direction.csv`, `coil_stats.csv`, the two figures,
`labels.csv`, `model/`, `predictions.csv`.

*On other videos (no stimulus):* `src/coil_direction_claude.py` measures the coil direction on
any video scored with `src/curl_classifier_claude.py` (posture every 10 s). The direction is scored
**by hand**, once per coiling episode and then every 10 min while it lasts; the script gives the time
spent coiled in each direction by day and by night (`plots/coil_day_night.png`), with a timeline,
% clockwise per hour and tests counted on episodes. Usage and method at the top of the file:
`python src/coil_direction_claude.py --project <curl project folder> score`, then `report`.
Exact package versions and install steps for these two scripts: `requirements_other_videos.txt`.

### 8. Final folder (`step8_final_folder.py`)

This step measures nothing new. It gathers every step in `results/final/`, which has its own
`README.md`:

| folder | content |
|---|---|
| `01_raw_videos` | video inventory |
| `02_rois` | ROI images and segmentation checks |
| `03_led_timing` | `stimuli.csv`, the exact timing of every stimulus, and the rejected flashes |
| `04_led_per_stimulus` | the LED before / after each stimulus |
| `05_pixel_change` | changed_px every 2 s, one figure per stimulus with all animals, one grid per animal |
| `06_before_after` | mean movement before vs after each stimulus |
| `07_stimulus_videos` | the step-5 clips |
| `08_automatic_scoring` | steps 6 and 7 |
| `09_manual_scoring` | **`manual_scoring.xlsx`**: one row per animal × stimulus, with drop-down lists and a link to the clip. The automatic scoring is on a separate sheet, so you can score blind first. This file is never overwritten. |

### Exclusions

Animal × time periods to leave out, for example an animal that escaped, are listed in
`config.EXCLUDE`. They are removed from steps 6, 7 and 8.

## Installation

Python 3.8+:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Video file names must contain the start time, e.g. `..._2026-11-25_06-45-09-483_Top.avi`.
Videos and `results/` are not part of the repository (see `.gitignore`).
