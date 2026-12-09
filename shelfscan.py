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
import json
import math
import os
import re
import sys

import cv2
import numpy as np
from sklearn.cluster import KMeans

DEFAULT_CLASSES = [
    "book", "stack of books", "potted plant", "vase", "candle", "picture frame",
    "figurine", "decorative box", "mug", "bowl", "lamp", "clock", "bookend",
    "basket", "sculpture", "jar", "trinket",
]
# Collapse detector vocabulary into tidy categories for the styling stage.
CATEGORY_MAP = {
    "book": "book", "stack of books": "book_stack", "potted plant": "plant",
    "vase": "vase", "candle": "candle", "picture frame": "frame",
    "figurine": "ornament", "sculpture": "ornament", "trinket": "ornament",
    "decorative box": "box", "basket": "box", "jar": "vessel", "mug": "vessel",
    "bowl": "vessel", "lamp": "lamp", "clock": "ornament", "bookend": "bookend",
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


def measure(mask, ppm):
    ys, xs = np.nonzero(mask)
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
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
def assign_shelves(items, tol_mm):
    """Items rest on boards, so their bottoms cluster. Gap > tol_mm starts a new shelf."""
    if not items:
        return []
    order = sorted(range(len(items)), key=lambda i: items[i]["bottom_mm"])
    shelves, cur = [], [order[0]]
    for i in order[1:]:
        if items[i]["bottom_mm"] - items[cur[-1]]["bottom_mm"] > tol_mm:
            shelves.append(cur)
            cur = [i]
        else:
            cur.append(i)
    shelves.append(cur)
    boards = []
    for s_idx, members in enumerate(shelves):
        board = float(np.max([items[i]["bottom_mm"] for i in members]))
        boards.append(round(board, 1))
        for i in members:
            items[i]["shelf"] = s_idx  # 0 = top shelf
    return boards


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


def annotate(img, items, masks, boards, ppm):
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


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--width-mm", type=float, required=True, help="inner width of the shelf unit")
    ap.add_argument("--height-mm", type=float, required=True, help="inner height of the shelf unit")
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
    a = ap.parse_args()

    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"Can't read {a.image}")
    os.makedirs(os.path.join(a.out, "cutouts"), exist_ok=True)

    # 1. rectify
    if a.corners:
        corners = np.array([[float(v) for v in p.split(",")] for p in a.corners.split(";")], np.float32)
    else:
        corners = pick_corners(img)
        print('Corners (reuse with --corners): "' + ";".join(f"{x:.0f},{y:.0f}" for x, y in corners) + '"')
    ppm = a.px_per_mm
    rect = rectify(img, corners, a.width_mm, a.height_mm, ppm)
    cv2.imwrite(os.path.join(a.out, "rectified.png"), rect)
    print(f"Rectified to {rect.shape[1]}x{rect.shape[0]} px ({ppm} px/mm)")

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
        it.update(measure(m, ppm))
        it["orientation"] = "upright" if it["height_mm"] >= 1.2 * it["width_mm"] else (
            "flat" if it["width_mm"] >= 1.2 * it["height_mm"] else "square")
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

    boards = assign_shelves(items, a.shelf_tol_mm)
    np.savez_compressed(os.path.join(a.out, "masks.npz"), *keep_masks)

    # outputs
    meta = {"image": a.image, "width_mm": a.width_mm, "height_mm": a.height_mm,
            "px_per_mm": ppm, "shelf_boards_mm": boards, "items": items}
    json.dump(meta, open(os.path.join(a.out, "items.json"), "w"), indent=1)
    cols = ["id", "shelf", "category", "label", "width_mm", "height_mm", "area_mm2", "orientation",
            "hex", "lightness", "chroma", "hue_deg", "visual_weight", "x_mm", "bottom_mm", "conf",
            "spine_text", "title_guess", "genre"]
    with open(os.path.join(a.out, "items.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for it in sorted(items, key=lambda r: (r["shelf"], r["x_mm"])):
            w.writerow(it)
    cv2.imwrite(os.path.join(a.out, "annotated.png"), annotate(rect, items, keep_masks, boards, ppm))

    print(f"\n{len(items)} items on {len(boards)} shelves -> {a.out}/")
    print(f"{'id':>3} {'shelf':>5} {'category':<11} {'W mm':>6} {'H mm':>6}  {'colour':<8} {'orient':<8}")
    for it in sorted(items, key=lambda r: (r["shelf"], r["x_mm"])):
        print(f"{it['id']:>3} {it['shelf']:>5} {it['category']:<11} {it['width_mm']:>6.0f} {it['height_mm']:>6.0f}  "
              f"{it['hex']:<8} {it['orientation']:<8}")


if __name__ == "__main__":
    main()
