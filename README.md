# Swim analyzer

Give it a freestyle video. It follows your body, measures your technique, and tells you what to
correct, how far off you are in percent, and the moments in the video where it happens. It can
also compare you with another swimmer, such as an international athlete in a YouTube clip.

Everything runs on your own computer. Your video is not uploaded anywhere.

## Install

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[ui,dev]"
```

The pose model downloads itself on the first run.

## Use it

**Upload page**

```bash
streamlit run app.py
```

**Command line**

```bash
# One angle
swim-analyzer --side my_side.mp4

# Several angles
swim-analyzer --side side.mp4 --front front.mp4 --bottom bottom.mp4

# Compared with a pro, using seconds 12 to 24 of a YouTube clip shown at quarter speed
swim-analyzer --side my_side.mp4 --reference "https://www.youtube.com/watch?v=..." \
    --ref-start 0:12 --ref-end 0:24 --ref-speed 0.25
```

Open `results/report.html`. It plays the whole clip, plots each measurement over time and shows every arm pull. The folder also holds the video with the skeleton drawn on, and
`report.json` with every number.

`--quality best` follows the swimmer noticeably better in murky water and takes about three times as long.
A graphics card or an Apple chip is used automatically.

## Filming

| Angle | Where to put the camera | What it can measure |
|---|---|---|
| **Side** (start here) | Underwater, about 0.5 m deep, 4-6 m from your lane, square to it | Elbow bend, catch, leg drop, body tilt, head, kick, stroke rate |
| **Front** | Underwater at the wall, you swimming towards it | Hand crossing over, body roll, elbow bend, stroke rate |
| **Bottom** | On the pool floor, looking straight up | Hand crossing over, body roll, sway, leg spread, stroke rate |
| **Top** | Above the water, looking straight down | As bottom, but splash and glare make it the least reliable |

- **Fix the camera in place.** A freely floating camera tilts and turns, which corrupts body tilt in particular.
  A small weight or suction mount is much better. Turn on horizon lock if you have it.
- 60 frames a second or more, narrow or linear lens, not wide.
- Whole body in frame, 4 or more arm strokes, one length per clip. Cut out the push-off and turn with `--start` and `--end`.
- Compare like with like: the same angle for you and the reference, and one continuous shot with no cuts.

## What the percentages mean

Each measurement has a target range and a limit, both in [`rules.py`](swim_analyzer/rules.py).
Inside the range is 0% error, rising in a straight line to 100% at the limit. A fault's error is the average
over every stroke or second measured. The overall figure is the weighted average, with uncertain
measurements counting for less.

Ranges for elbow bend, body roll and stroke rate are set around published measurements:
[McCabe et al. 2015](https://www.pure.ed.ac.uk/ws/files/21759131/McCabe_et_al_2015_accepted_version.pdf) and
[this study of 10 competitive swimmers](https://pmc.ncbi.nlm.nih.gov/articles/PMC7804020).
The other ranges, and all the limits and weights, are coaching rules of thumb. Adjust them with a coach.

## What it can get wrong

- It measures flat angles in a picture, not true 3D ones.
- The body tracker can lock on to the wrong limbs. A clip is **not scored** when the skeleton does not fit a swimmer's
  body in more than a quarter of frames, the swimmer is found in under half of them, or no freestyle arm pull is seen.
  These checks catch gross mistakes, not small ones, so look at the video with the skeleton before trusting a number.
- Bubbles, splash and the far arm in a side view hide joints. The report marks confidence and lists what it could not measure.
- Accuracy has been checked on simulated swimmers with known faults, plus one short real freestyle clip from the side.
  On free stock clips the tracker mostly failed: a man swimming partly towards the camera, and a front view.
  Both are now refused. One overhead clip of a whole freestyle swimmer was followed through all 7 arm pulls,
  and its hand positions were checked by eye. The bottom view has only been checked in simulation.
- From below or above, body roll is estimated from how narrow the shoulders look.
- Backstroke filmed from the side is detected and not scored. Other strokes are not recognised.

## How it works

`video.py` reads or downloads the clip → `pose.py` finds 17 body points per frame → `clean.py` removes
slips and smooths → `trust.py` refuses bad tracking → `metrics.py` measures → `rules.py` + `analyze.py` score → `render.py` + `report.py` present.

Two things make ordinary pose models work underwater: the color cast is removed, and each frame is turned so
the swimmer's head points up, because the models learned from upright people.

Run the tests with `pytest`. To add a measurement, compute it in `metrics.py`, describe it in `rules.py`,
and add a fault to `tests/swimmer.py` to prove it is measured correctly.

## Ideas for next

- A pose model trained on swimmers, such as [ViTPose fine-tuned on SwimXYZ](https://huggingface.co/willalexm/vitpose-l-swimxyz)
- Progress across sessions
- Breathing side and timing, and left-right arm timing
- Combining synced angles into 3D

## Built on

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [OpenCV](https://github.com/opencv/opencv),
[yt-dlp](https://github.com/yt-dlp/yt-dlp) and [Streamlit](https://github.com/streamlit/streamlit).

Ultralytics is licensed AGPL-3.0. Personal use is fine; if you distribute this or offer it as a service,
you need to follow that license or buy theirs. Download only videos you have the right to use.
