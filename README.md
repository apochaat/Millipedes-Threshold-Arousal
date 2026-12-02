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
| – | `config.py` | **all settings** (video folder, ROIs, thresholds, windows, day hours, exclusions) | – | – |
| – | `common.py` | shared tools: videos, true frame rate, preprocessing, day / night, exclusions | – | – |
| 1 | `step1_led.py` | mean grey level of the LED ROI, every frame, absolute time | `1_led/` | ~1 h per 12 h video, once |
| 2 | `step2_onsets.py` | stimulus onsets / offsets (half-height crossings), quality flag | `2_onsets/onsets.csv` | seconds |
| 3 | `step3_rois.py` | one ROI per animal, drawn once per video (or per piece of video) | `3_rois/rois.json` | a few clicks |
| 4 | `step4_pixel_change.py` | pixel change in each ROI, -30..+30 s around each stimulus | `4_pixel_change/` | ~15 s per stimulus |
| 6 | `step6_responses.py` | response / no response, latency, day vs night, sham control, paired test | `6_responses/` | seconds |
| 7 | `step7_motion_videos.py` | one clip per stimulus, moving pixels in red | `7_motion_videos/` | ~5 s per stimulus |
| 8 | `step8_states.py` | state of each animal, by hour, day vs night, tests | `8_states/` | ~4 s per stimulus, cached |
| 9 | `step9_final_folder.py` | final folder: every step, per-stimulus figures, results, manual-scoring sheet | `final/` | a few minutes |

(Step 5, per-animal figures, is now part of step 9.)

Run everything with **`arousal_pipeline.ipynb`**. It has one section per step, each followed by
quality checks (`OK` / `WARNING` lines and figures). Every step can also run from a terminal, which
is safer for the long steps:

```
python src/step1_led.py
python src/step2_onsets.py
python src/step3_rois.py
python src/step4_pixel_change.py
python src/step6_responses.py
python src/step7_motion_videos.py
python src/step8_states.py
python src/step9_final_folder.py
```

## Movement measure (step 4)

The method is that of
[pixel_change.ipynb](https://github.com/Nomnomnoma/CajalL2026_lulu/blob/main/pixel_change.ipynb):

- frames are downscaled to 960x540 and blurred (3x3) against compression noise;
- each sample compares the frame at *t* with the frame at *t* − 2 s, so slow movements add up over
  2 s while noise does not;
- the median change of the ROI is subtracted, which removes the LED flash and uniform lighting changes;
- **changed_px** = number of pixels that changed by more than 12 grey levels; **mean_diff** = mean
  absolute change.

A still animal gives `changed_px = 0`. A value at *t* covers *t* − 2 s .. *t*, so a movement that
starts at the stimulus shows from 0 to ~2.5 s. Samples are taken every 0.5 s, used for the
classification and the latency, and every 2 s for the figures (2 s = the lag, so consecutive
windows tile time).

## Responses (step 6)

- An animal is moving when `changed_px > 100`.
- *Active before*: the animal moved in the 10 s before the stimulus. These cases are not judged.
- *Response*: the animal was at rest before and moved within 5 s after the stimulus.
  *No response*: it stayed still.
- Control: the same rule is applied around a sham stimulus 20 s before the real one, where nothing
  happens. Stimulus and sham are compared with an exact McNemar test, paired by animal and hour.

## States (step 8)

At -1 s and +30 s, the animal is segmented (dark body on a light floor) and its compactness gives
its posture: curled, half-curled or stretched. If it was moving, it is "awake".

Successive hours of one animal are not independent, so day vs night is tested with the day / night
cycle as the unit: an exact sign-flip test on the per-cycle differences.

## Exclusions

Animal x time periods to leave out, for example an animal that escaped, are listed in
`config.EXCLUDE`. They are removed from steps 6, 8 and 9.

## Installation

Python 3.8+:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Video file names must contain the start time, e.g. `..._2026-11-25_06-45-09-483_Top.avi`.
Videos and `results/` are not part of the repository (see `.gitignore`).
