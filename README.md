# Railway Track Crack Detection

A computer-vision system that finds cracks and breaks in railway tracks, from
close-up photos of the rail surface and from videos recorded at the front of
a train. Built with Python and OpenCV, with a Flask web app for running checks
in the browser.

## Features

- **Photo check**: upload a track photo and get a *Cracked* / *Not Cracked* verdict, the annotated photo and the edge map behind the decision.
- **Video detection**: upload an inspection video and watch it play next to the processed track view, with the rails being checked drawn in green and any break circled in red.
- **Crack captures**: every confirmed break in a video is saved as an image of the track plus a close-up of the rail, at most one per second of video.
- **Screenshots** of any video frame, and adjustable **detection settings** (analysed area and sensitivity).

## How it works

### Photos: edge detection

For a close-up of the rail surface (`image crack tracker.ipynb`):

1. Resize to 800 px wide and convert to grayscale.
2. Subtract a large Gaussian blur to remove uneven lighting, so only fine detail is left.
3. Compute Sobel gradients and keep only strong edges (4 × 1.5 × the mean edge strength).
4. Apply oriented non-maximum suppression to thin the edges to one pixel, then close small gaps.
5. Compare edge pixels to background pixels. Above **0.7%**, the rail is marked **Cracked**.

If the photo is taken along the track (both rails visible), the app uses the rail check below instead. In that kind of photo, sleepers and ballast would otherwise count as cracks.

### Videos: rail tracking and break detection

The video view (`railway track video detection.ipynb`) shows the analysed area after
histogram equalisation, Gaussian blur and a vertical-line convolution filter that
highlights the rails.

Every sleeper and stone in a train-front video has sharp edges, so counting edges
alone always says "cracked". `rail_crack.py` looks only at the rails:

1. **Find the two rails.** A rail edge is a straight line with a strong edge along almost every row. Ballast edges point in all directions, so they can't pass.
2. **Straighten each rail** into a rectangular strip between its two edges.
3. **Keep the smoothest columns** of that strip: the rail's running surface.
4. **Look for a short dark break** across those columns, measured in robust standard deviations from the rail's normal brightness (sensitivity: low 9σ, normal 7σ, high 5.5σ).
5. **Confirm it:** a crack counts only when two checks in a row see it, which filters out one-frame glitches.

The rails are tracked from frame to frame and searched for again if they're lost.
Checks run in a background thread, so the video keeps playing at full speed.

This finds large defects such as broken rails and open gaps. Hairline cracks
are too small to see from a moving train.

## Setup

Requires Python 3.9 or newer.

```bash
git clone https://github.com/nabilkhancodex/railway-track-crack-detection.git
cd railway-track-crack-detection
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Usage

### Web app

```bash
python app.py
```

Open <http://127.0.0.1:5000>, then:

- **Photo check**: drop in a photo of the rail.
- **Video detection**: drop in a video recorded from the front of a train. By default the lower part of the frame is analysed. You can change the area and sensitivity under *Detection settings*.

Uploaded videos, crack images and screenshots are saved in `uploads/`, `cracks/` and
`screenshots/` next to `app.py`.

### Notebooks

The original desktop versions (Tkinter windows) are in the two notebooks. They
also need SciPy and Jupyter:

```bash
pip install scipy notebook
jupyter notebook
```

In `railway track video detection.ipynb`, set `input_video_path` to your video
and `left_point` / `right_point` / `top_point` to the area containing the rails.

## Project structure

```
├── app.py                               Flask web app (photo check + video detection)
├── rail_crack.py                        rail-tracking break detector for video
├── templates/index.html                 web page
├── image crack tracker.ipynb            original photo crack detector (Tkinter)
├── railway track video detection.ipynb  original video track detector (Tkinter)
└── requirements.txt
```

## Tech stack

Python · OpenCV · NumPy · Flask · imutils
