"""Crack check for railway video that looks only at the rails.

The photo method in the notebook counts every sharp edge, so in a video taken
from the front of a train the sleepers and ballast always look "cracked". This
check instead:

1. finds the two running rails in the analysed area. A rail edge is a straight
   line with a strong edge running along it in almost every row; ballast edges
   point every which way, so they can't pass,
2. straightens the strip between each rail's two edges into a rectangle,
3. keeps the columns of that strip that stay smooth along the rail,
4. reports a crack where a short dark break runs across those columns.

It finds large defects such as broken rails and open gaps. Hairline cracks are
too small to see from a moving train.
"""

import cv2
import numpy as np

# How far below the rail's normal brightness a break must be, in robust standard
# deviations. Lower finds fainter breaks but risks false alarms.
SENSITIVITY = {"low": 9.0, "normal": 7.0, "high": 5.5}

WORK_WIDTH = 320     # rails are searched for in a copy of the area this wide
NEAR = 0.50          # only the part of the area below this share of its height is used:
                     # rails are straight there even on a curve, and seen in most detail
STRIP_COLS = 32      # columns across the straightened rail strip
RAIL_COLS = 12       # columns kept as "the rail" (the smoothest ones)
MAX_BREAK_ROWS = 14  # a break taller than this is a shadow or a sleeper, not a crack
MIN_RAIL_PX = 24     # rows where the rail is narrower than this (far away) are not scanned;
                     # every part of the rail passes closer to the camera a moment later
WINDOW = 31          # rows in the running median that sets the rail's normal brightness
RESEARCH_EVERY = 10  # checks between full searches while the rails are lost
MIN_CONTRAST = 2.0   # a rail's edge must score this many times the typical line


def rolling_median(values, window=WINDOW):
    half = window // 2
    padded = np.pad(values, ((half, half),) + ((0, 0),) * (values.ndim - 1), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    return np.median(windows, axis=-1)


def line_scores(gx, gy, xt, xb, y0, y1, step=3):
    """How consistently each line from (xt, y0) to (xb, y1) has an edge running
    along it: the 30th percentile, over rows, of the gradient across the line."""
    w = gx.shape[1]
    rows = np.arange(y0, y1, step)
    t = (rows - y0) / float(y1 - y0)
    xs = xt[:, None] + (xb - xt)[:, None] * t[None, :]
    dx, dy = xb - xt, float(y1 - y0)
    norm = np.hypot(dx, dy)
    nx, ny = dy / norm, -dx / norm
    best = np.zeros(xs.shape, np.float32)
    base = np.round(xs).astype(int)
    for off in (-1, 0, 1):                         # allow the edge to wobble a pixel
        xi = np.clip(base + off, 0, w - 1)
        resp = np.abs(gx[rows[None, :], xi] * nx[:, None] + gy[rows[None, :], xi] * ny[:, None])
        np.maximum(best, resp, out=best)
    best[(xs < 0) | (xs >= w)] = 0
    return np.percentile(best, 30, axis=1)


class RailCrackDetector:
    def __init__(self, sensitivity="normal"):
        self.z = SENSITIVITY.get(sensitivity, SENSITIVITY["normal"])
        self.edges = None      # [[(xt, xb), (xt, xb)], [...]] per rail, in work pixels
        self.ref = None        # edge scores when the rails were found
        self.scale = 1.0
        self.y0 = self.y1 = 0
        self.since_search = RESEARCH_EVERY

    # ------------------------------------------------------------------ rails
    def _prepare(self, gray):
        self.scale = min(1.0, WORK_WIDTH / gray.shape[1])
        small = cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32)
        h = small.shape[0]
        self.y0, self.y1 = int(h * NEAR), h - 1
        self._small = small
        return cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)

    def _busyness(self, e1, e2):
        """How much the strip between two lines changes along its length (low for a rail)."""
        ys = np.arange(self.y0, self.y1, dtype=np.float32)
        t = (ys - self.y0) / (self.y1 - self.y0)
        x1 = e1[0] + (e1[1] - e1[0]) * t
        x2 = e2[0] + (e2[1] - e2[0]) * t
        lo, hi = np.minimum(x1, x2), np.maximum(x1, x2)
        lo, hi = lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo)   # stay off the edges themselves
        c = np.linspace(0.0, 1.0, 8, dtype=np.float32)
        map_x = (lo[:, None] + (hi - lo)[:, None] * c[None, :]).astype(np.float32)
        map_y = np.repeat(ys[:, None], 8, axis=1)
        strip = cv2.remap(self._small, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Relative to brightness, so a dark shadow doesn't pass for a smooth rail.
        return float(np.abs(np.diff(strip, axis=0)).mean() / (strip.mean() + 20.0))

    def _search(self, gx, gy):
        """Look at every plausible line, then pick the two rails and their edges."""
        w = gx.shape[1]
        XT, XB = np.meshgrid(np.arange(0, w, 4.0), np.arange(-w * 0.3, w * 1.3, 4.0))
        xt, xb = XT.ravel(), XB.ravel()
        a = (xb - xt) / (self.y1 - self.y0)
        keep = (np.abs(a) > 0.05) & (np.abs(a) < 1.5)
        xt, xb = xt[keep], xb[keep]
        sc = line_scores(gx, gy, xt, xb, self.y0, self.y1, step=4)
        peaks = []
        for k in np.argsort(-sc)[:400]:
            if all(abs(xt[k] - p[0]) > 8 or abs(xb[k] - p[1]) > 8 for p in peaks):
                peaks.append(self._refine(gx, gy, xt[k], xb[k], 3))
            if len(peaks) == 12:
                break
        left = [p for p in peaks if p[1] < p[0]]
        right = [p for p in peaks if p[1] > p[0]]
        best = None
        for l in left:
            for r in right:
                if r[0] <= l[0] or (r[1] - l[1]) < max(0.4 * w, r[0] - l[0]):
                    continue          # must start apart and spread out going down
                total = l[2] + r[2]
                if best is None or total > best[0]:
                    best = (total, l, r)
        if best is None:
            return None
        _, l, r = best
        # Real rails stand well clear of the other lines in the picture (about 3x or
        # more); in a close-up of rough texture nothing does, so there are no rails.
        if min(l[2], r[2]) < MIN_CONTRAST * float(np.median(sc)):
            return None
        gauge = r[1] - l[1]
        rails = []
        for main, group in ((l, left), (r, right)):
            # Strong edges near this rail: its own two edges, the edge of its foot,
            # the line of sleeper ends beside it...
            near = [p for p in group if p[2] >= 0.5 * main[2]
                    and abs(p[0] - main[0]) < 0.12 * gauge and abs(p[1] - main[1]) < 0.3 * gauge]
            pairs = [(p, q) for i, p in enumerate(near) for q in near[i + 1:]
                     if 0.02 * gauge < abs(p[1] - q[1]) < 0.2 * gauge]
            # If only one edge is seen, try typical rail widths on either side of it.
            for side in (-1, 1):
                for width in (0.04, 0.08):
                    pairs.append((main, (main[0] + side * width * 0.4 * gauge,
                                         main[1] + side * width * gauge, 0.0)))
            # The two edges of the rail itself enclose a smooth strip; any pair that
            # also takes in sleepers, fastenings or ballast does not. A thin shaded
            # sliver along the rail's side is smooth too, so of the smooth strips
            # take the widest: that is the whole rail.
            scored = [(self._busyness(p, q), abs(p[1] - q[1]), (p, q)) for p, q in pairs]
            calmest = min(s[0] for s in scored)
            smooth = [s for s in scored if s[0] <= 1.3 * calmest]
            rails.append(list(max(smooth, key=lambda s: s[1])[2]))
        return rails

    def _refine(self, gx, gy, xt, xb, reach):
        d = np.arange(-reach, reach + 1, 1.0)
        DT, DB = np.meshgrid(d, d)
        cxt, cxb = xt + DT.ravel(), xb + DB.ravel()
        sc = line_scores(gx, gy, cxt, cxb, self.y0, self.y1)
        k = int(np.argmax(sc))
        return (float(cxt[k]), float(cxb[k]), float(sc[k]))

    def _update_rails(self, gray):
        gx, gy = self._prepare(gray)
        if self.edges is not None:
            tracked = [[self._refine(gx, gy, e[0], e[1], 3) for e in rail] for rail in self.edges]
            # A rail is still there if its stronger edge keeps at least half its score
            # and its two edges haven't slid onto each other.
            gauge = tracked[1][0][1] - tracked[0][0][1]
            ok = all(max(t[2] for t in rail) >= 0.5 * max(self.ref[i])
                     and abs(rail[0][1] - rail[1][1]) > 0.015 * gauge
                     for i, rail in enumerate(tracked))
            if ok:
                self.edges = [[(t[0], t[1]) for t in rail] for rail in tracked]
                return True
            self.edges = None
        self.since_search += 1
        if self.since_search < RESEARCH_EVERY:
            return False
        self.since_search = 0
        found = self._search(gx, gy)
        if found is None:
            return False
        self.edges = [[(e[0], e[1]) for e in rail] for rail in found]
        self.ref = [[max(e[2], 1e-3) for e in rail] for rail in found]
        return True

    def band(self, side, ys):
        """Left and right x of one rail (0 left, 1 right) at rows ys of the full-size area."""
        s = self.scale
        y0, y1 = self.y0 / s, self.y1 / s
        t = (ys - y0) / (y1 - y0)
        xs = [(xt + (xb - xt) * t) / s for xt, xb in self.edges[side]]
        lo, hi = np.minimum(xs[0], xs[1]), np.maximum(xs[0], xs[1])
        pad = 0.08 * (hi - lo)
        return lo + pad, hi - pad

    def near_rows(self, height):
        return np.arange(int(self.y0 / self.scale), height, dtype=np.float32)

    # ------------------------------------------------------------------ breaks
    def _scan(self, gray, side):
        ys = self.near_rows(gray.shape[0])
        lo, hi = self.band(side, ys)
        wide = (hi - lo) >= MIN_RAIL_PX            # far away the rail is too thin to judge
        if wide.sum() < WINDOW * 2:
            return None, 0.0
        ys, lo, hi = ys[wide], lo[wide], hi[wide]
        t = np.linspace(0.0, 1.0, STRIP_COLS, dtype=np.float32)
        map_x = (lo[:, None] + (hi - lo)[:, None] * t[None, :]).astype(np.float32)
        map_y = np.repeat(ys[:, None], STRIP_COLS, axis=1)
        strip = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

        # The rail is the run of columns that changes least along its length.
        along = np.abs(strip - cv2.GaussianBlur(strip, (1, 0), sigmaX=0.1, sigmaY=6)).mean(axis=0)
        c0 = int(np.argmin(np.convolve(along, np.ones(RAIL_COLS), mode="valid")))
        rail = strip[:, c0:c0 + RAIL_COLS]

        # How much darker each pixel is than the rail's normal brightness there.
        dev = rail - rolling_median(rail)
        mad = np.median(np.abs(dev - np.median(dev, axis=0)), axis=0)
        z = dev / (1.4826 * mad + 2.0)
        row_z = np.median(z, axis=1)                  # most of the rail's width must darken
        share = (z < -self.z / 2).mean(axis=1)
        dark = (row_z < -self.z) & (share >= 0.7)

        best = None
        y = 0
        while y < len(dark):
            if not dark[y]:
                y += 1
                continue
            end = y
            while end < len(dark) and dark[end]:
                end += 1
            if end - y <= MAX_BREAK_ROWS:
                k = y + int(np.argmin(row_z[y:end]))
                if best is None or row_z[k] < best[0]:
                    cx = float(map_x[k, c0 + RAIL_COLS // 2])
                    best = (float(row_z[k]), cx, float(ys[k]), float(hi[k] - lo[k]))
            y = end
        return best, float(row_z.min())

    def check(self, area):
        """area: BGR image of the analysed area.

        Returns found (rails located), crack (a break was seen), where (x, y, size
        of the break in area pixels), side ("left" or "right" rail) and score
        (darkest break, in standard deviations)."""
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        if not self._update_rails(gray):
            return {"found": False, "crack": False, "where": None, "side": None, "score": 0.0}
        best, best_side, score = None, None, 0.0
        for side in (0, 1):
            hit, low = self._scan(gray, side)
            score = min(score, low)
            if hit and (best is None or hit[0] < best[0]):
                best, best_side = hit, ("left", "right")[side]
        where = (best[1], best[2], best[3]) if best else None
        return {"found": True, "crack": best is not None, "where": where, "side": best_side, "score": score}

    def rail_lines(self, height):
        """The two edges of each rail over the scanned rows, as ((x1, y1), (x2, y2)) in area pixels."""
        if self.edges is None:
            return []
        y_a, y_b = float(self.y0 / self.scale), float(height - 1)
        ys = np.array([y_a, y_b], np.float32)
        lines = []
        for side in (0, 1):
            lo, hi = self.band(side, ys)
            lines.append(((float(lo[0]), y_a), (float(lo[1]), y_b)))
            lines.append(((float(hi[0]), y_a), (float(hi[1]), y_b)))
        return lines
