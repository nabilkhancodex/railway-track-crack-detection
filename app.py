"""Web version of the two notebooks, served on http://127.0.0.1:5000

- Image crack detection: logic from "image crack tracker.ipynb"
- Video track detection: logic from "railway track video detection.ipynb",
  plus a crack check that looks only at the rails (rail_crack.py)

The Tkinter windows and cv2.imshow calls are replaced by a browser page;
the notebooks' image-processing code itself is unchanged.
"""

import base64
import math
import os
import threading
import time
import uuid
from datetime import datetime

import cv2
import imutils
import numpy as np
from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory

from rail_crack import SENSITIVITY, RailCrackDetector

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")
CRACK_DIR = os.path.join(BASE_DIR, "cracks")  # images of cracks found in videos
for folder in (UPLOAD_DIR, SCREENSHOT_DIR, CRACK_DIR):
    os.makedirs(folder, exist_ok=True)

CAPTURE_GAP = 1.0  # seconds of video between saved crack images

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB uploads

font = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------
# Image crack detection (from "image crack tracker.ipynb")
# --------------------------------------------------------------------------
CRACK_RATIO_THRESHOLD = 0.7  # percent of white to black pixels


def orientated_non_max_suppression(mag, ang):
    ang_quant = np.round(ang / (np.pi / 4)) % 4
    winE = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]])
    winSE = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    winS = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]])
    winSW = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])

    magE = non_max_suppression(mag, winE)
    magSE = non_max_suppression(mag, winSE)
    magS = non_max_suppression(mag, winS)
    magSW = non_max_suppression(mag, winSW)

    mag[ang_quant == 0] = magE[ang_quant == 0]
    mag[ang_quant == 1] = magSE[ang_quant == 1]
    mag[ang_quant == 2] = magS[ang_quant == 2]
    mag[ang_quant == 3] = magSW[ang_quant == 3]
    return mag


def non_max_suppression(data, win):
    # The notebook used scipy.ndimage.filters.maximum_filter(data, footprint=win,
    # mode='constant'). cv2.dilate is the same maximum filter for these symmetric
    # footprints on non-negative data, and avoids SciPy, whose DLLs Windows
    # Smart App Control blocks on this machine.
    data_max = cv2.dilate(data, win.astype(np.uint8))
    data_max[data != data_max] = 0
    return data_max


def crack_ratio(img):
    """The notebook's process_image steps (with_nmsup = True path), up to the
    white/black pixel ratio. Returns (resized image, edge mask, white, black, ratio)."""
    img = imutils.resize(img, width=800)

    gray_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fudgefactor = 1.5
    sigma = 50
    kernel = 2 * math.ceil(2 * sigma) + 1

    gray_image = gray_image / 255.0
    blur = cv2.GaussianBlur(gray_image, (kernel, kernel), sigma)
    gray_image = cv2.subtract(gray_image, blur)

    sobelx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)

    mag = np.hypot(sobelx, sobely)
    ang = np.arctan2(sobely, sobelx)

    threshold = 4 * fudgefactor * np.mean(mag)
    mag[mag < threshold] = 0

    mag = orientated_non_max_suppression(mag, ang)
    mag[mag > 0] = 255
    mag = mag.astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    result = cv2.morphologyEx(mag, cv2.MORPH_CLOSE, kernel)
    num_white = int(np.sum(result == 255))
    num_black = int(np.sum(result == 0))
    ratio = (num_white / num_black) * 100 if num_black else float("inf")
    return img, result, num_white, num_black, ratio


def process_image(img):
    """Photo check: crack_ratio plus the notebook's Cracked / Not Cracked label."""
    img, result, num_white, num_black, ratio = crack_ratio(img)
    cracked = ratio > CRACK_RATIO_THRESHOLD

    label = "Cracked" if cracked else "Not Cracked"
    cv2.putText(img, label, (0, 30), font, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    print(num_white, num_black, ratio, label)

    return img, result, num_white, num_black, ratio, cracked


def to_data_uri(image, ext=".png"):
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError("Could not encode image")
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# --------------------------------------------------------------------------
# Video track detection (from "railway track video detection.ipynb")
# --------------------------------------------------------------------------
STREAM_HEIGHT = 540  # height of the side-by-side picture sent to the browser
RED = (43, 0, 228)     # BGR of the page's signal red: cracks
GREEN = (90, 135, 0)   # BGR of the page's signal green: rails being watched
WHITE = (235, 235, 235)  # the analysed area's outline

TRACK_KERNEL = np.array([
    [-1, 1, 0, 1, -1],
    [-1, 1, 0, 1, -1],
    [-1, 1, 0, 1, -1],
    [-1, 1, 0, 1, -1],
    [-1, 1, 0, 1, -1],
])


def detect_track(frame, kernel, first, old_valid_frame):
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    histeqaul_frame = cv2.equalizeHist(gray_frame)
    blur_frame = cv2.GaussianBlur(histeqaul_frame, (5, 5), 5)

    if first is True:
        merge_frame = blur_frame
        old_valid_frame = merge_frame.copy()
    else:
        merge_frame = cv2.addWeighted(blur_frame, 0.2, old_valid_frame, 0.8, 0)
        old_valid_frame = merge_frame.copy()

    conv_frame = cv2.filter2D(merge_frame, -1, kernel)
    cv2.putText(conv_frame, "Railway Track Detection", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return conv_frame


streams = {}
streams_lock = threading.Lock()


def parse_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_sensitivity(value):
    return value if value in SENSITIVITY else "normal"


def side_by_side(original, processed, height=STREAM_HEIGHT):
    def fit(img):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        return cv2.resize(img, (max(1, int(w * height / h)), height), interpolation=cv2.INTER_AREA)

    gap = np.full((height, 8, 3), 14, np.uint8)
    return np.hstack([fit(original), gap, fit(processed)])


def draw_crack_banner(img, text="Crack found"):
    scale, thick = 0.9, 2
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    cv2.rectangle(img, (12, 12), (12 + tw + 28, 12 + th + base + 20), RED, -1)
    cv2.putText(img, text, (26, 12 + th + 10), cv2.FONT_HERSHEY_DUPLEX, scale,
                (255, 255, 255), thick, cv2.LINE_AA)


def auto_crop(w, h):
    """The lower part of the frame, nearly full width, where both rails are in a
    forward-facing camera. (The notebook's 330/450/840 can still be typed in.)"""
    return round(h * 0.46), round(w * 0.06), round(w * 0.94)


def fit_crop(form, w, h):
    """Read top/left/right from a form (empty means automatic); fall back to the
    whole frame if they don't fit."""
    auto_top, auto_left, auto_right = auto_crop(w, h)
    top = parse_int(form.get("top"), auto_top)
    left = parse_int(form.get("left"), auto_left)
    right = parse_int(form.get("right"), auto_right)
    warning = None
    if not (0 <= top < h - 10 and 0 <= left < right - 10 and right <= w):
        warning = (f"Top {top}, left {left}, right {right} does not fit this "
                   f"{w}×{h} video, so the whole frame is analysed instead.")
        top, left, right = 0, 0, w
    return top, left, right, warning


def mark_rails(img, rails, where=None, offset=(0, 0)):
    """Draw the checked rails in green and a break, if any, circled in red.
    rails and where are in area pixels; offset is where the area starts in img."""
    ox, oy = offset
    thick = max(2, img.shape[0] // 300)
    for (x1, y1), (x2, y2) in rails:
        cv2.line(img, (int(x1) + ox, int(y1) + oy), (int(x2) + ox, int(y2) + oy), GREEN, thick)
    if where:
        x, y, size = where
        cv2.circle(img, (int(x) + ox, int(y) + oy), int(max(24, size)), RED, thick + 2)


def closeup_of(area, where, width=400):
    """An enlarged square of the area around a break."""
    x, y, size = where
    half = int(max(40, 1.6 * size))
    y0, y1 = max(0, int(y) - half), min(area.shape[0], int(y) + half)
    x0, x1 = max(0, int(x) - half), min(area.shape[1], int(x) + half)
    return cv2.resize(area[y0:y1, x0:x1], (width, int(width * (y1 - y0) / max(1, x1 - x0))),
                      interpolation=cv2.INTER_CUBIC)


def check_track_photo(img):
    """Rail check for a photo taken along the track, like a frame of the video.
    Returns None when no pair of rails is found (for example a close-up), so the
    caller can fall back to the notebook's edge method."""
    h, w = img.shape[:2]
    top, left, right = auto_crop(w, h)
    area = img[top:, left:right]
    detector = RailCrackDetector("normal")
    r = detector.check(area)
    if not r["found"]:
        return None
    rails = detector.rail_lines(area.shape[0])
    marked = img.copy()
    mark_rails(marked, rails, r["where"], (left, top))
    if r["crack"]:
        second = closeup_of(area, r["where"])
    else:                                  # show the track area with the rails that were checked
        second = imutils.resize(marked[top:, left:right], width=800)
    marked = imutils.resize(marked, width=800)
    label = "Cracked" if r["crack"] else "Not Cracked"
    cv2.putText(marked, label, (0, 30), font, 0.8, (0, 0, 255), 2, cv2.LINE_AA)   # as in the notebook
    return {
        "method": "rails",
        "cracked": bool(r["crack"]),
        "label": label,
        "side": r["side"],
        "annotated": to_data_uri(marked, ".jpg"),
        "mask": to_data_uri(second, ".jpg"),
        "facts": [["Method", "Rail check"], ["Rails found", "Both"],
                  ["Break", f"{r['side'].capitalize()} rail" if r["crack"] else "None"]],
    }


class CrackWatcher:
    """Runs the rail crack check (rail_crack.py) on the newest video frame in a
    background thread, so the video keeps playing at full speed.

    A crack counts only when two checks in a row see a break, which filters out
    one-frame glitches. Then the track area of that frame, with the break
    circled, and a close-up of the rail there are saved to the cracks folder
    (at most one per CAPTURE_GAP seconds of video)."""

    def __init__(self, sensitivity, prefix):
        self.detector = RailCrackDetector(sensitivity)
        self.prefix = prefix
        self.found = False     # rails located in the newest check
        self.rails = []        # rail edges to draw, ((x1, y1), (x2, y2)) in area pixels
        self.cracked = False   # the newest check confirmed a break
        self.where = None      # (x, y, size) of that break in area pixels
        self.checked = 0
        self.hits = 0
        self.captures = []
        self._seen_before = False
        self._last_capture = None
        self._cond = threading.Condition()
        self._pending = None
        self._busy = False
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, crop, t):
        """Offer a frame's track area, taken at t seconds into the video."""
        with self._cond:
            if self._busy or self._pending is not None or self._closed:
                return
            self._pending = (crop.copy(), t)
            self._cond.notify()

    def _save(self, area, rails, where, side, t):
        zoom = closeup_of(area, where)
        marked = area.copy()
        mark_rails(marked, rails, where)
        if marked.shape[1] > 900:
            marked = imutils.resize(marked, width=900)

        name = f"{self.prefix}_{t:06.2f}s"
        cv2.imwrite(os.path.join(CRACK_DIR, name + ".jpg"), marked, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(os.path.join(CRACK_DIR, name + "_closeup.jpg"), zoom, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Crack image saved: {os.path.join(CRACK_DIR, name + '.jpg')}")
        return {"t": round(t, 2), "side": side, "name": name + ".jpg",
                "photo": f"/cracks/{name}.jpg", "closeup": f"/cracks/{name}_closeup.jpg"}

    def close(self, wait=1.0):
        with self._cond:
            self._closed = True
            self._cond.notify()
        self._thread.join(wait)

    def _run(self):
        while True:
            with self._cond:
                while self._pending is None and not self._closed:
                    self._cond.wait()
                if self._pending is None:
                    return
                (area, t), self._pending, self._busy = self._pending, None, True
            capture = None
            try:
                r = self.detector.check(area)
                rails = self.detector.rail_lines(area.shape[0]) if r["found"] else []
                confirmed = r["crack"] and self._seen_before
                self._seen_before = r["crack"]
                if confirmed and (self._last_capture is None or t - self._last_capture >= CAPTURE_GAP):
                    self._last_capture = t
                    capture = self._save(area, rails, r["where"], r["side"], t)
            except Exception as exc:  # keep the video playing even if one check fails
                print(f"Crack check failed at {t:.2f}s: {exc}")
                with self._cond:
                    self._busy = False
                continue
            with self._cond:
                self.found = r["found"]
                self.rails = rails
                self.cracked = confirmed
                self.where = r["where"] if confirmed else None
                self.checked += 1
                self.hits += int(confirmed)
                if capture:
                    self.captures.append(capture)
                self._busy = False


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html", threshold=CRACK_RATIO_THRESHOLD)


@app.post("/image/detect")
def image_detect():
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify(error="Choose an image file first."), 400
    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="That file could not be read as an image."), 400

    # A photo along the track (rails visible): check the rails only, since the
    # edge method counts every sleeper and stone as a crack in such photos.
    rail_result = check_track_photo(img)
    if rail_result:
        return jsonify(rail_result)

    # Otherwise (a close-up of a surface): the notebook's edge method.
    annotated, mask, num_white, num_black, ratio, cracked = process_image(img)
    return jsonify(
        method="edges",
        cracked=bool(cracked),
        label="Cracked" if cracked else "Not Cracked",
        ratio=ratio,
        threshold=CRACK_RATIO_THRESHOLD,
        annotated=to_data_uri(annotated, ".jpg"),
        mask=to_data_uri(mask, ".png"),
        facts=[["Edge pixels", f"{num_white:,}"], ["Background", f"{num_black:,}"],
               ["Analysed at", f"{mask.shape[1]} × {mask.shape[0]}"]],
    )


@app.post("/video/upload")
def video_upload():
    file = request.files.get("video")
    if not file or not file.filename:
        return jsonify(error="Choose a video file first."), 400

    ext = os.path.splitext(file.filename)[1].lower() or ".mp4"
    vid = uuid.uuid4().hex
    path = os.path.join(UPLOAD_DIR, vid + ext)
    file.save(path)

    cap = cv2.VideoCapture(path)
    ok, frame = cap.read()
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if not ok or frame is None:
        os.remove(path)
        return jsonify(error="That file could not be read as a video."), 400
    if total <= 1:
        os.remove(path)
        return jsonify(error="That looks like a photo, not a video. Use Photo check for photos."), 400

    h, w = frame.shape[:2]
    top, left, right, warning = fit_crop(request.form, w, h)
    sensitivity = parse_sensitivity(request.form.get("sensitivity"))

    # Readable start for crack image names, from the uploaded file's name
    stem = os.path.splitext(os.path.basename(file.filename))[0]
    label = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:40].strip("_") or "video"

    with streams_lock:
        streams[vid] = {
            "path": path, "label": label, "width": w, "height": h,
            "top": top, "left": left, "right": right, "sensitivity": sensitivity,
            "latest": None, "frames": 0, "total": total, "watcher": None,
            "finished": False, "stop": False, "gen": 0,
        }
    return jsonify(id=vid, width=w, height=h, top=top, left=left, right=right,
                   sensitivity=sensitivity, total=total, warning=warning)


@app.post("/video/crop/<vid>")
def video_crop(vid):
    """Change the analysed area and sensitivity; the page then restarts the stream."""
    state = streams.get(vid)
    if state is None:
        abort(404)
    top, left, right, warning = fit_crop(request.form, state["width"], state["height"])
    sensitivity = parse_sensitivity(request.form.get("sensitivity"))
    with streams_lock:
        state["gen"] += 1  # ends the running stream; the page opens a new one
        state.update(top=top, left=left, right=right, sensitivity=sensitivity,
                     frames=0, finished=False, watcher=None)
    return jsonify(width=state["width"], height=state["height"],
                   top=top, left=left, right=right, sensitivity=sensitivity, warning=warning)


@app.get("/video/stream/<vid>")
def video_stream(vid):
    state = streams.get(vid)
    if state is None:
        abort(404)

    def generate():
        cap = cv2.VideoCapture(state["path"])
        # A newer stream of the same video makes any older one stop.
        with streams_lock:
            state["gen"] += 1
            my_gen = state["gen"]
            run = datetime.now().strftime("%H%M%S")
            watcher = CrackWatcher(state["sensitivity"], f"crack_{state['label']}_{run}")
            state.update(frames=0, finished=False, stop=False, watcher=watcher)
        top, left, right = state["top"], state["left"], state["right"]

        # Play at the video's own speed, skipping frames if processing falls behind.
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_time = 1.0 / (fps if fps and 1 <= fps <= 240 else 20.0)
        start = time.perf_counter()
        pos = 0  # frames read from the file so far

        # Same as the notebook: `first` stays True, so each frame is processed on its own.
        first = True
        old_valid_frame = None
        try:
            while not state["stop"] and state["gen"] == my_gen:
                due = int((time.perf_counter() - start) / frame_time)
                ended = False
                while pos < due:
                    if not cap.grab():
                        ended = True
                        break
                    pos += 1
                if ended:
                    break
                r, frame = cap.read()
                if not r or frame is None:
                    break
                pos += 1

                valid_frame = frame[top:, left:right]
                track_detection = detect_track(valid_frame, TRACK_KERNEL, first, old_valid_frame)
                watcher.submit(valid_frame, (pos - 1) * frame_time)
                state["latest"] = frame
                state["frames"] = pos

                shown = frame.copy()
                thick = max(3, frame.shape[0] // 300)
                cv2.rectangle(shown, (left, top), (right - 1, shown.shape[0] - 1), WHITE, max(2, thick // 2))
                for (x1, y1), (x2, y2) in watcher.rails:      # the rails being checked
                    cv2.line(shown, (int(x1) + left, int(y1) + top), (int(x2) + left, int(y2) + top), GREEN, thick)
                where = watcher.where
                if watcher.cracked and where:
                    cv2.circle(shown, (int(where[0]) + left, int(where[1]) + top),
                               int(max(24, where[2])), RED, thick + 3)
                combined = side_by_side(shown, track_detection)
                if watcher.cracked:
                    draw_crack_banner(combined)
                ok, buf = cv2.imencode(".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")

                wait = start + pos * frame_time - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
        finally:
            cap.release()
            watcher.close()
            if state["gen"] == my_gen:
                state["finished"] = True
            print("finish")

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/video/status/<vid>")
def video_status(vid):
    state = streams.get(vid)
    if state is None:
        abort(404)
    w = state["watcher"]
    return jsonify(
        frames=state["frames"], total=state["total"], finished=state["finished"],
        sensitivity=state["sensitivity"],
        found=bool(w and w.found),            # rails located in the newest check
        crack=bool(w and w.cracked),          # the newest check confirmed a break
        checked=w.checked if w else 0,        # checks run so far in this playback
        hits=w.hits if w else 0,              # of which confirmed a break
        captures=list(w.captures) if w else [],  # saved crack images, oldest first
    )


@app.post("/video/stop/<vid>")
def video_stop(vid):
    state = streams.get(vid)
    if state is None:
        abort(404)
    state["stop"] = True
    return jsonify(ok=True)


@app.post("/video/screenshot/<vid>")
def video_screenshot(vid):
    state = streams.get(vid)
    if state is None:
        abort(404)
    frame = state["latest"]
    if frame is None:
        return jsonify(error="No frame has been shown yet."), 400
    name = datetime.now().strftime("screenshot_%Y%m%d_%H%M%S_%f.jpg")
    cv2.imwrite(os.path.join(SCREENSHOT_DIR, name), frame)
    print(f"Screenshot saved to: {os.path.join(SCREENSHOT_DIR, name)}")
    return jsonify(url=f"/screenshots/{name}", name=name)


@app.get("/screenshots/<path:name>")
def screenshot_file(name):
    return send_from_directory(SCREENSHOT_DIR, name)


@app.get("/cracks/<path:name>")
def crack_file(name):
    return send_from_directory(CRACK_DIR, name)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
