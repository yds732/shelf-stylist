#!/usr/bin/env python3
"""
shelfscan.py - Part 1 of the bookshelf stylist.

Photo of a shelf  ->  every item found, measured in mm, labelled, colour-profiled,
assigned to a shelf, and cut out as a transparent PNG (ready for re-arranging later).

Pipeline
  1. Rectify   : click the 4 inner corners of the shelf unit -> perspective-corrected,
                 metric image (PX_PER_MM pixels per millimetre).
  2. Detect    : YOLO-World open-vocabulary detector (auto) or draw boxes yourself (manual)
                 or load boxes from JSON.
  3. Segment   : SAM 2 masks (auto) or GrabCut (classical, no ML needed).
  4. Measure   : width / height / area in mm, orientation, fill ratio.
  5. Colour    : k-means in CIELAB -> dominant colour, hue angle, chroma, lightness.
  6. Shelves   : items are clustered by where they rest (their bottom edge).
  7. OCR (opt) : read book spines with Tesseract, look up genre on Open Library.

Usage examples
  python shelfscan.py shelf.jpg --width-mm 800 --height-mm 1000            # auto, click corners
  python shelfscan.py shelf.jpg --width-mm 800 --height-mm 1000 --mode manual
  python shelfscan.py shelf.jpg --width-mm 800 --height-mm 1000 \
        --corners "102,80;1850,120;1820,2300;90,2260" --mode boxes --boxes boxes.json
"""
import argparse
import csv
import html
import json
import math
import os
import re
import sys
import webbrowser

import cv2
import numpy as np
from sklearn.cluster import KMeans

DEFAULT_CLASSES = [
    "book", "stack of books", "potted plant", "vase", "candle", "picture frame",
    "figurine", "decorative box", "mug", "bowl", "lamp", "clock", "bookend",
    "basket", "sculpture", "jar", "trinket", "row of books", "decorative plate", "framed art",
    "cake stand", "camera",
]
# Collapse detector vocabulary into tidy categories for the styling stage.
CATEGORY_MAP = {
    "book": "book", "stack of books": "book_stack", "potted plant": "plant",
    "vase": "vase", "candle": "candle", "picture frame": "frame",
    "figurine": "ornament", "sculpture": "ornament", "trinket": "ornament",
    "decorative box": "box", "basket": "box", "jar": "vessel", "mug": "vessel",
    "bowl": "vessel", "lamp": "lamp", "clock": "ornament", "bookend": "bookend",
    "row of books": "book_row", "decorative plate": "wall_decor", "framed art": "frame",
    "cake stand": "stand", "camera": "ornament", "sphere": "ornament", "driftwood": "ornament",
}
GENRE_KEYWORDS = [
    "fiction", "fantasy", "science fiction", "mystery", "thriller", "romance",
    "history", "biography", "poetry", "philosophy", "science", "mathematics",
    "engineering", "art", "design", "cooking", "travel", "economics", "psychology",
    "children", "classics", "drama", "politics", "religion", "self-help",
]


# ----------------------------------------------------------------------------- GUI helpers
def _fit_scale(img, max_side=1200):
    return min(1.0, max_side / max(img.shape[:2]))


def pick_corners(img):
    """Click 4 corners (any order). Enter/space to confirm, r to reset, Esc to quit."""
    s = _fit_scale(img)
    disp0 = cv2.resize(img, None, fx=s, fy=s)
    pts = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / s, y / s))

    win = "Click the 4 INNER corners of the shelf unit (Enter=ok, r=reset)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        disp = disp0.copy()
        for i, (x, y) in enumerate(pts):
            cv2.circle(disp, (int(x * s), int(y * s)), 6, (0, 0, 255), -1)
            cv2.putText(disp, str(i + 1), (int(x * s) + 8, int(y * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(win, disp)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 32) and len(pts) == 4:
            break
        if k == ord("r"):
            pts.clear()
        if k == 27:
            sys.exit("Cancelled.")
    cv2.destroyWindow(win)
    return np.array(pts, dtype=np.float32)


def pick_two_points(img, ref_mm):
    """Click both ends of something whose real length you know (Enter=ok, r=reset)."""
    s = _fit_scale(img)
    disp0 = cv2.resize(img, None, fx=s, fy=s)
    pts = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 2:
            pts.append((x / s, y / s))

    win = f"Click both ends of the {ref_mm:g} mm reference (Enter=ok, r=reset)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        disp = disp0.copy()
        for x, y in pts:
            cv2.circle(disp, (int(x * s), int(y * s)), 5, (0, 0, 255), -1)
        if len(pts) == 2:
            cv2.line(disp, *[(int(x * s), int(y * s)) for x, y in pts], (0, 0, 255), 2)
        cv2.imshow(win, disp)
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 32) and len(pts) == 2:
            break
        if k == ord("r"):
            pts.clear()
        if k == 27:
            sys.exit("Cancelled.")
    cv2.destroyWindow(win)
    return np.array(pts, dtype=np.float32)


def draw_boxes_manually(img):
    """Drag a box round each item (Enter after each, Esc when done), then type labels."""
    s = _fit_scale(img)
    disp = cv2.resize(img, None, fx=s, fy=s)
    rois = cv2.selectROIs("Draw a box per item: Enter after each, Esc when finished", disp, showCrosshair=False)
    cv2.destroyAllWindows()
    out = []
    print(f"\nLabel each box. Options: {', '.join(sorted(set(CATEGORY_MAP.values())))}")
    for i, (x, y, w, h) in enumerate(rois):
        label = input(f"  box {i + 1} label [book]: ").strip() or "book"
        out.append({"label": label, "box": [x / s, y / s, (x + w) / s, (y + h) / s], "conf": 1.0})
    return out


# ----------------------------------------------------------------------------- 1. rectify
def order_corners(pts):
    pts = np.asarray(pts, dtype=np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def rectify(img, corners, width_mm, height_mm, px_per_mm):
    W, H = int(round(width_mm * px_per_mm)), int(round(height_mm * px_per_mm))
    src = order_corners(corners)
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC)


# ----------------------------------------------------------------------------- 2+3. detect & segment
def detect_auto(img, classes, conf, model_name):
    try:
        from ultralytics import YOLOWorld
    except ImportError:
        sys.exit("Auto mode needs: pip install ultralytics   (or use --mode manual)")
    model = YOLOWorld(model_name)
    model.set_classes(classes)
    r = model.predict(img, conf=conf, agnostic_nms=True, iou=0.5, verbose=False)[0]
    dets = []
    for box, c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        dets.append({"label": classes[int(c)], "box": box.tolist(), "conf": float(p)})
    return dets


def masks_sam(img, dets, model_name):
    from ultralytics import SAM
    sam = SAM(model_name)
    r = sam(img, bboxes=[d["box"] for d in dets], verbose=False)[0]
    masks = []
    for poly in r.masks.xy:
        m = np.zeros(img.shape[:2], np.uint8)
        if len(poly):
            cv2.fillPoly(m, [poly.astype(np.int32)], 1)
        masks.append(m.astype(bool))
    return masks


def mask_grabcut(img, box, others=(), sliver_px=7, iters=5):
    """Classical foreground segmentation inside a box. No ML weights required.
    `others` = boxes of the other items: their cores are forced to background, so a
    mask can't bleed into a touching neighbour. Slivers thinner than `sliver_px`
    (e.g. a strip of shelf board) are removed with a morphological opening."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)
    if x2 - x1 < 6 or y2 - y1 < 6:
        m = np.zeros((H, W), bool)
        m[y1:y2, x1:x2] = True
        return m
    pad = 4  # GrabCut needs some 'definitely background' border
    rx1, ry1, rx2, ry2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    roi = img[ry1:ry2, rx1:rx2]
    rect = (x1 - rx1, y1 - ry1, x2 - x1, y2 - y1)
    gc = np.full(roi.shape[:2], cv2.GC_BGD, np.uint8)
    gc[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = cv2.GC_PR_FGD
    for ob in others:  # neighbours' cores (shrunk 15% each side) are definitely not us
        ox1, oy1, ox2, oy2 = ob
        mx, my = 0.15 * (ox2 - ox1), 0.15 * (oy2 - oy1)
        a1, b1 = int(ox1 + mx) - rx1, int(oy1 + my) - ry1
        a2, b2 = int(ox2 - mx) - rx1, int(oy2 - my) - ry1
        a1, b1, a2, b2 = max(0, a1), max(0, b1), min(roi.shape[1], a2), min(roi.shape[0], b2)
        if a2 > a1 and b2 > b1:
            gc[b1:b2, a1:a2] = cv2.GC_BGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, gc, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
        sub = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD))
    except cv2.error:
        sub = np.zeros(roi.shape[:2], bool)
        sub[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = True
    # strip thin slivers (shelf-board edges, neighbour edges), keep largest blob, fill holes
    sub = sub.astype(np.uint8)
    if sliver_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (sliver_px, sliver_px))
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, k)  # bridge thin light bands (spine text, stripes)
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, k)   # then drop thin slivers
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sub)
    if n > 1:
        sub = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sub = cv2.drawContours(np.zeros_like(sub), cnts, -1, 1, -1).astype(bool)
    if sub.sum() < 0.3 * rect[2] * rect[3]:  # GrabCut failed -> trust the box
        sub[:] = False
        sub[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = True
    m = np.zeros((H, W), bool)
    m[ry1:ry2, rx1:rx2] = sub
    return m


# ----------------------------------------------------------------------------- 4+5. measure & colour
def colour_profile(img, mask, k=3):
    px = img[mask]
    if len(px) > 20000:
        px = px[np.random.default_rng(0).choice(len(px), 20000, replace=False)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    lab = np.column_stack([lab[:, 0] * 100 / 255, lab[:, 1] - 128, lab[:, 2] - 128])  # true CIELAB
    k = max(1, min(k, len(lab)))
    km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(lab)
    counts = np.bincount(km.labels_, minlength=k)
    order = np.argsort(-counts)
    palette = []
    for i in order:
        L, a, b = km.cluster_centers_[i]
        palette.append({"lab": [round(float(L), 1), round(float(a), 1), round(float(b), 1)],
                        "hex": lab_to_hex(L, a, b), "share": round(float(counts[i] / counts.sum()), 3)})
    L, a, b = km.cluster_centers_[order[0]]
    return {
        "hex": palette[0]["hex"],
        "lightness": round(float(L), 1),
        "chroma": round(float(math.hypot(a, b)), 1),
        "hue_deg": round(float(math.degrees(math.atan2(b, a)) % 360), 1),
        "palette": palette,
    }


def lab_to_hex(L, a, b):
    lab8 = np.array([[[L * 255 / 100, a + 128, b + 128]]], dtype=np.float32).clip(0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(lab8, cv2.COLOR_LAB2BGR)[0, 0]
    return "#{:02x}{:02x}{:02x}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))


def measure(mask, ppm, box=None, snap_mm=10):
    """Size from the mask's extent. If a mask edge stops more than snap_mm inside the
    detection box (white-on-white, or the item is partly hidden behind another), the
    box edge is used for that side instead."""
    ys, xs = np.nonzero(mask)
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    if box is not None:
        bx1, by1, bx2, by2 = [int(round(v)) for v in box]
        lim = snap_mm * ppm
        x1 = bx1 if x1 - bx1 > lim else x1
        y1 = by1 if y1 - by1 > lim else y1
        x2 = bx2 - 1 if bx2 - 1 - x2 > lim else x2
        y2 = by2 - 1 if by2 - 1 - y2 > lim else y2
    w_px, h_px = x2 - x1 + 1, y2 - y1 + 1
    return {
        "bbox_px": [int(x1), int(y1), int(x2), int(y2)],
        "x_mm": round(x1 / ppm, 1),
        "bottom_mm": round((y2 + 1) / ppm, 1),
        "width_mm": round(w_px / ppm, 1),
        "height_mm": round(h_px / ppm, 1),
        "area_mm2": round(mask.sum() / ppm ** 2, 0),
        "fill_ratio": round(float(mask.sum() / (w_px * h_px)), 3),
    }


# ----------------------------------------------------------------------------- 6. shelves
def assign_shelves(items, tol_mm, ppm, boards_px=None, dividers_px=None):
    """Work out which shelf (and bay) every item belongs to.

    1. Stacked items: if an item's bottom edge sits inside the upper part of another item
       that it overlaps horizontally (a vase on a pile of books), it is `stacked_on` that item
       and inherits its shelf.
    2. Boards: the bottoms of everything else cluster where they rest on a board. A cluster
       with 2+ items is a board (its median bottom = board height). Or pass boards_px.
    3. Floating items (hung on the back wall, propped behind something) belong to the first
       board at or below them.
    Returns board heights in mm, top to bottom (shelf 0 = top)."""
    if not items:
        return []
    tol = tol_mm * ppm
    bx = [it["bbox_px"] for it in items]
    support = [None] * len(items)
    for i, (x1, y1, x2, y2) in enumerate(bx):
        best = None
        for j, (u1, v1, u2, v2) in enumerate(bx):
            if i == j or not (y1 < v1):  # i must start above j
                continue
            overlap = min(x2, u2) - max(x1, u1)
            if overlap < 0.6 * (x2 - x1):  # most of i's width must be supported by j
                continue
            if v1 - 8 * ppm <= y2 <= v2 - tol:  # i's base touches j's top (within 8 mm), above j's base
                if best is None or v1 < bx[best][1]:
                    best = j
        support[i] = best

    free = [i for i in range(len(items)) if support[i] is None]
    if boards_px:
        boards = sorted(float(b) for b in boards_px)
    else:
        order = sorted(free, key=lambda i: bx[i][3])
        clusters, cur = [], [order[0]]
        for i in order[1:]:
            if bx[i][3] - bx[cur[-1]][3] > tol:
                clusters.append(cur)
                cur = [i]
            else:
                cur.append(i)
        clusters.append(cur)
        real = [c for c in clusters if len(c) >= 2] or clusters
        boards = sorted(float(np.median([bx[i][3] for i in c])) for c in real)

    for i in free:
        b = bx[i][3]
        below = [k for k, y in enumerate(boards) if y >= b - tol]
        items[i]["shelf"] = below[0] if below else int(np.argmin([abs(y - b) for y in boards]))
        items[i]["stacked_on"] = None
    for i in range(len(items)):
        j, seen = i, set()
        while support[j] is not None and j not in seen:
            seen.add(j)
            j = support[j]
        if support[i] is not None:
            items[i]["shelf"] = items[j]["shelf"]
            items[i]["stacked_on"] = items[support[i]]["id"]

    divs = sorted(dividers_px or [])
    for it in items:
        cx = (it["bbox_px"][0] + it["bbox_px"][2]) / 2
        it["bay"] = int(sum(cx > d for d in divs))
    return [round(b / ppm, 1) for b in boards]


# ----------------------------------------------------------------------------- 7. OCR + genre (optional)
def read_spine(img, mask):
    try:
        import pytesseract
    except ImportError:
        return ""
    ys, xs = np.nonzero(mask)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    best = ""
    for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        im = g if rot is None else cv2.rotate(g, rot)
        for inv in (False, True):
            im2 = 255 - im if inv else im
            txt = pytesseract.image_to_string(im2, config="--psm 6")
            txt = " ".join(re.findall(r"[A-Za-z][A-Za-z'&:-]{2,}", txt))
            if len(txt) > len(best):
                best = txt
    return best


def lookup_genre(text):
    if len(text) < 4:
        return None, None
    try:
        import requests
        r = requests.get("https://openlibrary.org/search.json",
                         params={"q": text, "limit": 1, "fields": "title,author_name,subject"}, timeout=8)
        docs = r.json().get("docs", [])
    except Exception:
        return None, None
    if not docs:
        return None, None
    d = docs[0]
    subjects = " ".join(d.get("subject", [])[:40]).lower()
    genre = next((g for g in GENRE_KEYWORDS if g in subjects), None)
    title = d.get("title", "") + (f" - {d['author_name'][0]}" if d.get("author_name") else "")
    return title, genre


# ----------------------------------------------------------------------------- outputs
def save_cutout(img, mask, path):
    ys, xs = np.nonzero(mask)
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgba = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = (mask[y1:y2, x1:x2] * 255).astype(np.uint8)
    cv2.imwrite(path, rgba)


def annotate(img, items, masks, boards, ppm, dividers_mm=()):
    out = img.copy()
    over = img.copy()
    rng = np.random.default_rng(1)
    for it, m in zip(items, masks):
        col = tuple(int(c) for c in rng.integers(60, 255, 3))
        over[m] = col
    out = cv2.addWeighted(over, 0.35, out, 0.65, 0)
    for b in boards:
        y = int(b * ppm)
        cv2.line(out, (0, y), (out.shape[1], y), (0, 0, 255), 2)
    for d in dividers_mm:
        x = int(d * ppm)
        cv2.line(out, (x, 0), (x, out.shape[0]), (255, 0, 255), 2)
    fs = max(0.4, out.shape[1] / 2400)
    for it, m in zip(items, masks):
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 2)
        x1, y1, x2, y2 = it["bbox_px"]
        txt = [f"#{it['id']} {it['category']}", f"{it['width_mm']:.0f}x{it['height_mm']:.0f}mm"]
        for j, t in enumerate(txt):
            org = (x1 + 3, y1 + int(18 * fs * 2) * (j + 1))
            cv2.putText(out, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 4)
            cv2.putText(out, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1)
    return out



# ----------------------------------------------------------------------------- visual report
def write_report(out_dir, meta):
    """Self-contained HTML report: photo, to-scale shelf map, colour spectrum, item cards."""
    items, W, H = meta["items"], meta["width_mm"], meta["height_mm"]
    boards = meta["shelf_boards_mm"]
    esc = html.escape

    # --- to-scale shelf map (SVG in mm units)
    rects = []
    for it in items:
        y = it["bottom_mm"] - it["height_mm"]
        tip = f"#{it['id']} {it['category']} · {it['width_mm']:.0f}×{it['height_mm']:.0f} mm · {it['hex']}"
        txt_col = "#fff" if it["lightness"] < 55 else "#111"
        rects.append(
            f'<g class="it" data-id="{it["id"]}"><title>{esc(tip)}</title>'
            f'<rect x="{it["x_mm"]}" y="{y}" width="{it["width_mm"]}" height="{it["height_mm"]}" '
            f'rx="2" fill="{it["hex"]}" stroke="rgba(0,0,0,.35)" stroke-width="1"/>'
            f'<text x="{it["x_mm"] + it["width_mm"] / 2}" y="{it["bottom_mm"] - 8}" fill="{txt_col}" '
            f'font-size="{max(9, min(16, it["width_mm"] * 0.45)):.0f}" text-anchor="middle">{it["id"]}</text></g>')
    board_lines = "".join(
        f'<rect x="0" y="{b}" width="{W}" height="6" fill="#8a6a4a"/>' for b in boards if b < H - 3)
    board_lines += "".join(
        f'<rect x="{d - 4}" y="0" width="8" height="{H}" fill="#8a6a4a" opacity=".7"/>' for d in meta.get("dividers_mm", []))
    svg = (f'<svg viewBox="-10 -10 {W + 20} {H + 20}" class="map">'
           f'<rect x="-6" y="-6" width="{W + 12}" height="{H + 12}" fill="#6b4f36" rx="4"/>'
           f'<rect x="0" y="0" width="{W}" height="{H}" fill="#f4efe8"/>{board_lines}{"".join(rects)}</svg>')

    # --- colour spectrum: chromatic items by hue, neutrals by lightness
    chroma_items = sorted([i for i in items if i["chroma"] >= 12], key=lambda i: i["hue_deg"])
    neutrals = sorted([i for i in items if i["chroma"] < 12], key=lambda i: -i["lightness"])
    total_w = sum(i["width_mm"] for i in items) or 1
    spectrum = "".join(
        f'<div class="bar" style="flex:{i["width_mm"]};background:{i["hex"]}" '
        f'title="#{i["id"]} {esc(i["category"])} {i["hex"]}"></div>' for i in chroma_items + neutrals)

    # --- category breakdown
    cats = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    maxc = max(cats.values()) if cats else 1
    cat_rows = "".join(
        f'<div class="cat"><span>{esc(c)}</span><div class="cbar" style="width:{100 * n / maxc:.0f}%"></div><b>{n}</b></div>'
        for c, n in sorted(cats.items(), key=lambda kv: -kv[1]))

    # --- item cards
    cards = []
    for it in sorted(items, key=lambda r: (r["shelf"], r.get("bay", 0), r["x_mm"])):
        sw = "".join(f'<span class="sw" style="background:{p["hex"]};flex:{p["share"]}" title="{p["hex"]} {p["share"]*100:.0f}%"></span>'
                     for p in it["palette"])
        extra = ""
        if it.get("title_guess") or it.get("genre"):
            extra = f'<div class="ocr">{esc(it.get("title_guess") or "")}<br><i>{esc(it.get("genre") or "")}</i></div>'
        elif it.get("spine_text"):
            extra = f'<div class="ocr"><i>"{esc(it["spine_text"][:60])}"</i></div>'
        cards.append(f"""
      <div class="card" data-id="{it['id']}">
        <div class="thumb"><img src="cutouts/item_{it['id']:02d}.png" alt="item {it['id']}"></div>
        <div class="meta">
          <div class="row"><b>#{it['id']}</b><span class="tag">{esc(it['category'])}</span></div>
          <div class="dims">{it['width_mm']:.0f} × {it['height_mm']:.0f} mm</div>
          <div class="sub">shelf {it['shelf'] + 1}{f" · bay {it['bay'] + 1}" if meta.get("dividers_mm") else ""}{f" · on #{it['stacked_on']}" if it.get("stacked_on") is not None else ""} · {it['orientation']} · {it['hex']}</div>
          <div class="pal">{sw}</div>{extra}
        </div>
      </div>""")

    n_books = sum(1 for i in items if i["category"] in ("book", "book_stack"))
    used = sum(i["width_mm"] for i in items if i.get("stacked_on") is None)  # stacked items share a footprint
    shelf_len = W * max(1, len(boards))
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Shelf scan</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 :root{{--bg:#faf8f5;--card:#fff;--ink:#1d1d1f;--mute:#6e6e73;--line:#e6e1da;--acc:#b5651d}}
 *{{box-sizing:border-box}} body{{margin:0;font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;background:var(--bg);color:var(--ink)}}
 header{{padding:28px 32px 8px}} h1{{margin:0;font-size:26px;letter-spacing:-.02em}} h2{{font-size:15px;text-transform:uppercase;letter-spacing:.08em;color:var(--mute);margin:0 0 12px}}
 .stats{{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}} .stat{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 14px}} .stat b{{display:block;font-size:20px}} .stat span{{color:var(--mute);font-size:12px}}
 main{{padding:16px 32px 48px;display:grid;gap:22px}} .panel{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px}}
 .two{{display:grid;grid-template-columns:1fr 1fr;gap:22px}} @media(max-width:900px){{.two{{grid-template-columns:1fr}}}}
 .photo img{{width:100%;border-radius:8px;display:block}} .map{{width:100%;max-height:640px;display:block}}
 .map .it{{cursor:pointer}} .map .it:hover rect,.map .it.hl rect{{stroke:var(--acc);stroke-width:4}} .map text{{font-family:inherit;font-weight:600;pointer-events:none}}
 .spectrum{{display:flex;height:56px;border-radius:8px;overflow:hidden;border:1px solid var(--line)}} .bar{{min-width:3px}}
 .note{{color:var(--mute);font-size:13px;margin-top:8px}}
 .cat{{display:grid;grid-template-columns:110px 1fr 28px;align-items:center;gap:10px;margin:6px 0}} .cbar{{height:12px;background:var(--acc);border-radius:6px;opacity:.75}} .cat b{{text-align:right}}
 .cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:14px}}
 .card{{display:flex;gap:12px;border:1px solid var(--line);border-radius:12px;padding:10px;background:#fff;transition:.15s}} .card.hl,.card:hover{{border-color:var(--acc);box-shadow:0 2px 12px rgba(181,101,29,.15)}}
 .thumb{{width:76px;height:96px;flex:none;border-radius:8px;display:flex;align-items:center;justify-content:center;
   background:repeating-conic-gradient(#eee 0 25%,#fff 0 50%) 0 0/14px 14px}} .thumb img{{max-width:100%;max-height:100%}}
 .meta{{min-width:0;flex:1}} .row{{display:flex;gap:8px;align-items:center}} .tag{{background:#f3ebe2;color:#7a4a1c;border-radius:99px;padding:1px 9px;font-size:12px}}
 .dims{{font-size:18px;font-weight:600;margin-top:2px}} .sub{{color:var(--mute);font-size:12px}} .pal{{display:flex;height:12px;border-radius:4px;overflow:hidden;margin-top:6px}} .ocr{{font-size:12px;margin-top:6px}}
</style></head><body>
<header><h1>Shelf scan</h1>
 <div class="stats">
  <div class="stat"><b>{len(items)}</b><span>items</span></div>
  <div class="stat"><b>{len(boards)}</b><span>shelves</span></div>
  <div class="stat"><b>{n_books}</b><span>books / stacks</span></div>
  <div class="stat"><b>{W:.0f} × {H:.0f}</b><span>unit, mm</span></div>
  <div class="stat"><b>{100 * used / shelf_len:.0f}%</b><span>shelf length used</span></div>
 </div></header>
<main>
 <div class="two">
  <section class="panel photo"><h2>Detected</h2><img src="annotated.png" alt="annotated shelf"></section>
  <section class="panel"><h2>Shelf map · to scale</h2>{svg}<div class="note">Hover an item to highlight its card.</div></section>
 </div>
 <div class="two">
  <section class="panel"><h2>Colour spectrum</h2><div class="spectrum">{spectrum}</div>
   <div class="note">Every item sorted by hue (neutrals at the end), width ∝ real width. A preview of a rainbow arrangement.</div></section>
  <section class="panel"><h2>Categories</h2>{cat_rows}</section>
 </div>
 <section class="panel"><h2>Items</h2><div class="cards">{"".join(cards)}</div></section>
</main>
<script>
 const hl=(id,on)=>document.querySelectorAll('[data-id="'+id+'"]').forEach(e=>e.classList.toggle('hl',on));
 document.querySelectorAll('[data-id]').forEach(e=>{{
   e.addEventListener('mouseenter',()=>hl(e.dataset.id,true));
   e.addEventListener('mouseleave',()=>hl(e.dataset.id,false));
   if(e.classList.contains('it')) e.addEventListener('click',()=>document.querySelector('.card[data-id="'+e.dataset.id+'"]').scrollIntoView({{behavior:'smooth',block:'center'}}));
 }});
</script>
</body></html>"""
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--width-mm", type=float, help="inner width of the shelf unit (corner mode)")
    ap.add_argument("--height-mm", type=float, help="inner height of the shelf unit (corner mode)")
    ap.add_argument("--ref-mm", type=float, help="NO TAPE MEASURE? real length of something in the photo "
                    "(e.g. 152 = long side of a 6x4in print, 297 = A4 long side). Photo must be square-on.")
    ap.add_argument("--ref-points", help='"x1,y1;x2,y2" photo pixels of the two ends of the reference (skip clicking)')
    ap.add_argument("--boards-px", help="comma-separated y pixels of shelf surfaces (override auto)")
    ap.add_argument("--dividers-px", help="comma-separated x pixels of vertical dividers between bays")
    ap.add_argument("--corners", help='"x,y;x,y;x,y;x,y" in photo pixels (skip clicking)')
    ap.add_argument("--px-per-mm", type=float, default=2.0)
    ap.add_argument("--mode", choices=["auto", "manual", "boxes"], default="auto")
    ap.add_argument("--boxes", help="JSON list of {label, box:[x1,y1,x2,y2]} in RECTIFIED pixels")
    ap.add_argument("--classes", help="comma-separated detector vocabulary")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--det-model", default="yolov8m-worldv2.pt")
    ap.add_argument("--seg", choices=["auto", "sam", "grabcut"], default="auto")
    ap.add_argument("--sam-model", default="sam2.1_b.pt")
    ap.add_argument("--shelf-tol-mm", type=float, default=30)
    ap.add_argument("--ocr", action="store_true", help="read book spines + look up genre")
    ap.add_argument("--out", default="shelf_out")
    ap.add_argument("--no-open", action="store_true", help="don't open the report in a browser")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"Can't read {a.image}")
    os.makedirs(os.path.join(a.out, "cutouts"), exist_ok=True)

    # 1. scale: either rectify from 4 corners + unit size, or a known-length reference
    if a.ref_mm:
        if a.ref_points:
            rp = np.array([[float(v) for v in p.split(",")] for p in a.ref_points.split(";")], np.float32)
        else:
            rp = pick_two_points(img, a.ref_mm)
            print('Reference (reuse with --ref-points): "' + ";".join(f"{x:.0f},{y:.0f}" for x, y in rp) + '"')
        ppm = float(np.linalg.norm(rp[1] - rp[0]) / a.ref_mm)
        rect = img
        a.width_mm, a.height_mm = round(img.shape[1] / ppm, 1), round(img.shape[0] / ppm, 1)
        print(f"Scale from reference: {ppm:.3f} px/mm  (photo spans {a.width_mm:.0f} x {a.height_mm:.0f} mm)")
    elif not (a.width_mm and a.height_mm):
        sys.exit("Give either --width-mm and --height-mm (tape-measured unit), or --ref-mm (known object).")
    if a.ref_mm:
        pass
    elif a.corners:
        corners = np.array([[float(v) for v in p.split(",")] for p in a.corners.split(";")], np.float32)
    else:
        corners = pick_corners(img)
        print('Corners (reuse with --corners): "' + ";".join(f"{x:.0f},{y:.0f}" for x, y in corners) + '"')
    if not a.ref_mm:
        ppm = a.px_per_mm
        rect = rectify(img, corners, a.width_mm, a.height_mm, ppm)
        print(f"Rectified to {rect.shape[1]}x{rect.shape[0]} px ({ppm} px/mm)")
    cv2.imwrite(os.path.join(a.out, "rectified.png"), rect)

    # 2. detect
    classes = [c.strip() for c in a.classes.split(",")] if a.classes else DEFAULT_CLASSES
    if a.mode == "auto":
        dets = detect_auto(rect, classes, a.conf, a.det_model)
    elif a.mode == "manual":
        dets = draw_boxes_manually(rect)
    else:
        with open(a.boxes) as f:
            dets = json.load(f)
    print(f"Detected {len(dets)} items")
    if not dets:
        sys.exit("Nothing found - try --conf 0.05 or --mode manual")
    json.dump(dets, open(os.path.join(a.out, "detections.json"), "w"), indent=1)  # editable, re-run with --mode boxes

    # 3. segment
    use_sam = a.seg == "sam" or (a.seg == "auto" and a.mode == "auto")
    if use_sam:
        try:
            masks = masks_sam(rect, dets, a.sam_model)
        except Exception as e:
            print(f"SAM unavailable ({e}); falling back to GrabCut")
            use_sam = False
    if not use_sam:
        sliver = max(3, int(round(3.5 * ppm)))  # ~3.5 mm
        masks = [mask_grabcut(rect, d["box"], [o["box"] for j, o in enumerate(dets) if j != i], sliver)
                 for i, d in enumerate(dets)]

    # 4-7. measure, colour, OCR
    items, keep_masks = [], []
    for d, m in zip(dets, masks):
        if m.sum() < 50:
            continue
        it = {"id": len(items), "label": d["label"],
              "category": CATEGORY_MAP.get(d["label"], d["label"]), "conf": round(d.get("conf", 1.0), 3)}
        it.update(measure(m, ppm, d["box"]))
        tall, wide = it["height_mm"] >= 1.2 * it["width_mm"], it["width_mm"] >= 1.2 * it["height_mm"]
        if it["category"] in ("book", "book_stack", "book_row"):
            it["orientation"] = "upright" if tall else ("flat" if wide else "square")
        else:
            it["orientation"] = "tall" if tall else ("wide" if wide else "square")
        col = colour_profile(rect, m)
        it.update({k: col[k] for k in ("hex", "lightness", "chroma", "hue_deg")})
        it["palette"] = col["palette"]
        it["visual_weight"] = round(it["area_mm2"] * (1 - it["lightness"] / 100) * (1 + it["chroma"] / 100), 0)
        if a.ocr and it["category"] in ("book", "book_stack"):
            it["spine_text"] = read_spine(rect, m)
            it["title_guess"], it["genre"] = lookup_genre(it["spine_text"])
        save_cutout(rect, m, os.path.join(a.out, "cutouts", f"item_{it['id']:02d}.png"))
        items.append(it)
        keep_masks.append(m)

    to_list = lambda v: [float(x) for x in v.split(",")] if v else None
    boards = assign_shelves(items, a.shelf_tol_mm, ppm, to_list(a.boards_px), to_list(a.dividers_px))
    dividers_mm = [round(d / ppm, 1) for d in (to_list(a.dividers_px) or [])]
    np.savez_compressed(os.path.join(a.out, "masks.npz"), *keep_masks)

    # outputs
    meta = {"image": a.image, "width_mm": a.width_mm, "height_mm": a.height_mm,
            "px_per_mm": round(ppm, 4), "scale_from": f"reference {a.ref_mm} mm" if a.ref_mm else "corners + unit size",
            "shelf_boards_mm": boards, "dividers_mm": dividers_mm, "items": items}
    json.dump(meta, open(os.path.join(a.out, "items.json"), "w"), indent=1)
    cols = ["id", "shelf", "bay", "stacked_on", "category", "label", "width_mm", "height_mm", "area_mm2", "orientation",
            "hex", "lightness", "chroma", "hue_deg", "visual_weight", "x_mm", "bottom_mm", "conf",
            "spine_text", "title_guess", "genre"]
    with open(os.path.join(a.out, "items.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for it in sorted(items, key=lambda r: (r["shelf"], r["bay"], r["x_mm"])):
            w.writerow(it)
    cv2.imwrite(os.path.join(a.out, "annotated.png"), annotate(rect, items, keep_masks, boards, ppm, dividers_mm))
    report = write_report(a.out, meta)

    print(f"\n{len(items)} items on {len(boards)} shelves -> {a.out}/")
    print(f"{'id':>3} {'shelf':>5} {'bay':>3} {'category':<11} {'W mm':>6} {'H mm':>6}  {'colour':<8} {'orient':<8} on")
    for it in sorted(items, key=lambda r: (r["shelf"], r["bay"], r["x_mm"])):
        on = "" if it["stacked_on"] is None else f"#{it['stacked_on']}"
        print(f"{it['id']:>3} {it['shelf']:>5} {it['bay']:>3} {it['category']:<11} {it['width_mm']:>6.0f} "
              f"{it['height_mm']:>6.0f}  {it['hex']:<8} {it['orientation']:<8} {on}")
    print(f"\nVisual report: {os.path.abspath(report)}")
    if not a.no_open:
        webbrowser.open("file://" + os.path.abspath(report))


if __name__ == "__main__":
    main()
