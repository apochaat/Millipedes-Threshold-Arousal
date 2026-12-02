# Arousal threshold in millipedes

Video analysis of an arousal-threshold experiment in millipedes. The animals are filmed from above
(12 h AVI files, 1920x1080, ~15 fps, infrared). Every hour a stimulus (a ~0.5 s vibration) is
delivered together with an LED that is visible in the video. The pipeline:

1. finds every stimulus from the LED;
2. measures the movement of each animal around it;
3. classifies each stimulus as response / no response, by day and by night, against a sham-stimulus
   control;
4. scores the state of each animal (awake, or resting curled / half-curled / stretched);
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
| 7 | `step7_states.py` | state of each animal, by hour, day vs night, tests | `7_states/` | ~4 s per stimulus, cached |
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

*Check:* on an example, the counted pixels are on the animal. At rest, changed_px is exactly 0 in
many samples. The mean just after the onset is not higher than before, so the LED flash is not
counted as movement.
*Outputs:* `4_pixel_change/samples_<step>.csv` (one row per stimulus × animal × time),
`means_<step>.csv`, mean curves.

### 5. Motion videos (`step5_motion_videos.py`)

This step makes one clip per stimulus, from -30 s to +30 s, played in real time. The pixels counted
in changed_px are shown in red, with the ROIs, the changed_px value of each ROI, the time from the
stimulus, and a STIMULUS banner while the LED is on. It is the visual check of step 4: what is
counted as movement can be seen directly. The clips are also what you watch for manual scoring.

*Output:* `5_motion_videos/stim_XX_<date>_<time>.mp4`, with the stimulus at 0:30.

### 6. Responses (`step6_responses.py`)

For every animal and every stimulus:

- the animal is *moving* when `changed_px > MOVE_THRESHOLD` (100);
- *active before*: it moved in the 10 s before the stimulus. These cases cannot be judged and are
  left out of the percentages;
- *response*: it was at rest before and moved within `RESPONSE` (5 s) after the stimulus. The
  latency is the first moving sample. *No response*: it stayed still.

**Control**: exactly the same rule is applied around a sham stimulus 20 s before the real one
(`CONTROL`), where nothing happens. This gives the chance that a resting animal starts moving on
its own. Stimulus and sham are compared with an exact McNemar test, paired by animal and hour.
The step also gives the smallest effect the data could have detected (power), and the % response
for several thresholds and windows (sensitivity).

*Check:* the conclusion does not depend on the threshold or window chosen (sensitivity table).
*Outputs:* `6_responses/classification.csv`, `summary.csv`, `stats.csv`, `stats_power.txt`, and
figures (grid, percentages, % moving after the stimulus vs after the sham).

### 7. States (`step7_states.py`)

At -1 s and +30 s, and every 5 s, each animal is segmented on one frame (dark body on a light
floor). The walls of the boxes are removed first: they are dark like the animals, but static. The
compactness of the body (its area / the area of the smallest circle around it) gives its posture:

- curled ≥ 0.55;
- half-curled ≥ 0.30;
- stretched below 0.30;
- not visible if the body is much smaller than usual (hidden, or outside the ROI).

If the animal moved (changed_px, as in step 4), its state is "awake (moving)"; otherwise it is
"rest - <posture>". The coil diameter is also given, in pixels and mm.

Day vs night is compared on two measures:
- % awake;
- among resting animals, % curled.

Successive hours of one animal are not independent, so the unit of the test is the day / night
cycle (a day and the night that follows): an exact sign-flip test on the per-cycle differences
% night − % day. With 4 cycles per animal the smallest possible p is 0.125. The frames read are
cached, so `--figures` redoes the statistics and figures in seconds.

*Check:* in `check_<sequence>.jpg` the red mask covers the animal and the yellow circle fits it.
*Outputs:* `7_states/states.csv` (before / after per stimulus × animal), `states_timeline.csv`
(every 5 s), `states_summary.csv`, `states_stats_<before|after>.csv`, figures by hour, day vs
night, and over the whole recording.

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
