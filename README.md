# Shelf Stylist

A computer-vision and optimisation tool that **measures everything on a bookshelf from a single photo, then rearranges it to look good.**

| Part | Status | What it does |
|---|---|---|
| 1. `shelfscan.py` | ✅ done | Photo → every item found, measured in mm, categorised, colour-profiled, assigned to a shelf, and cut out |
| 2. Stylist | 🚧 next | Scores arrangements on colour flow, visual balance, rhythm and negative space, then searches for the best one |
| 3. Render | 🚧 next | Before/after image of the new arrangement plus a list of moves |

![Visual report](example/report_preview.jpg)

*Example output on a synthetic angled photo with known sizes: **mean error 1.4 mm, max 4 mm, every item assigned to the correct shelf.***

## Quick test (no AI downloads needed)

```bash
python shelfscan.py example/synthetic_shelf.jpg --width-mm 800 --height-mm 1000 \
  --corners "130,90;940,150;915,1210;150,1165" --mode boxes --boxes example/boxes.json --out example_out
```

## Setup (once)

```bash
python3 -m venv venv && source venv/bin/activate      # Windows: py -m venv venv  then  venv\Scripts\activate
python -m pip install -r requirements.txt
```
The first auto run downloads the YOLO-World and SAM 2 weights (about 200 MB). A laptop CPU is fine, at about 10–30 s per photo.
For spine reading (optional), also install Tesseract: `brew install tesseract` (Mac) or the UB-Mannheim installer (Windows).

## Taking the photo

- Stand square-on and fill the frame with the shelf unit. Mild angles are fine because the script corrects perspective.
- Use even light and avoid strong shadows or flash glare.
- Measure the **inner opening** of the unit (the width and height between the sides, top and bottom) with a tape measure. All scaling comes from these two numbers.

## Running it

```bash
# Auto: click the 4 inner corners, and AI finds and segments everything
python shelfscan.py shelf.jpg --width-mm 800 --height-mm 1000

# Plus reading book spines and guessing genres
python shelfscan.py shelf.jpg --width-mm 800 --height-mm 1000 --ocr

# Manual: draw a box around each item yourself (useful as a fallback / ground truth)
python shelfscan.py shelf.jpg --width-mm 800 --height-mm 1000 --mode manual
```

**Corner window:** click the 4 corners in any order, press Enter to confirm, or r to reset.
**Manual mode:** drag a box, press Enter, repeat for each item, then press Esc and type a label for each box in the terminal.

### No tape measure? Use something of known size
If the photo is taken roughly square-on, you can skip the unit measurements and corner clicks. Give the real length of any object in the shot (a standard 6×4" print = 152 mm, A4 = 297 mm, a credit card = 85.6 mm) and click its two ends:
```bash
python shelfscan.py shelf.jpg --ref-mm 152 --dividers-px 668
```
`--dividers-px` gives the x-pixel position of any vertical divider between bays. Items then get a `bay` number as well as a `shelf`. The script prints a reusable `--ref-points "..."` string after you click.

**Stacked and hung items.** A vase on a pile of books is recorded as `stacked_on` that pile and inherits its shelf. Items hung on the back wall are assigned to the shelf below them. If the automatic shelf finding gets confused, pass the shelf surfaces yourself with `--boards-px "575,953,1415,1870"`.

### Fixing what the detector got wrong
Every run writes `shelf_out/detections.json`. You can edit it to delete false hits, fix labels or nudge boxes, then re-run on exactly those boxes:
```bash
python shelfscan.py shelf.jpg --width-mm 800 --height-mm 1000 --mode boxes --boxes shelf_out/detections.json \
    --corners "x,y;x,y;x,y;x,y"
```
(After you click the corners, the script prints a ready-made `--corners "..."` string. Copy it for repeat runs so you don't have to click again.)

### Useful knobs
| flag | what it does |
|---|---|
| `--conf 0.08` | detector threshold. Lower it if items are missed |
| `--classes "book,plant,vase,..."` | change the detector vocabulary (anything you can name) |
| `--det-model yolov8l-worldv2.pt` | bigger and more accurate detector, but slower |
| `--seg grabcut` | classical segmentation, no SAM download needed |
| `--shelf-tol-mm 30` | how close item bottoms must be to count as the same shelf |
| `--px-per-mm 2` | resolution of the corrected image |

## Outputs (`shelf_out/`)

| file | contents |
|---|---|
| `report.html` | **visual report. Opens in your browser automatically after each run** (photo, to-scale shelf map, colour spectrum, item cards). Use `--no-open` to stop it popping up |
| `items.csv` | one row per item: shelf, bay, stacked_on, category, W×H mm, area, orientation, colour hex, lightness, chroma, hue, visual weight |
| `items.json` | the same, plus the colour palette, pixel boxes, shelf-board positions and OCR results. **Part 2 reads this** |
| `annotated.png` | the corrected photo with masks, IDs, sizes and detected shelf lines, for checking results and for the portfolio |
| `rectified.png` | the perspective-corrected image at a fixed px/mm |
| `cutouts/item_XX.png` | each item as a transparent PNG, for re-compositing the new arrangement |
| `masks.npz`, `detections.json` | raw masks and boxes |

## How it works

1. **Rectify.** A homography maps the four clicked corners to a rectangle of known size, so 1 px = 0.5 mm everywhere.
2. **Detect.** YOLO-World is an *open-vocabulary* detector: you name the classes in text and don't need to retrain it.
3. **Segment.** SAM 2 turns each box into a pixel mask. The fallback is GrabCut, a classical graph-cut method. Neighbouring items' cores are forced to background so masks can't bleed into each other, and morphological closing and opening bridge spine text and remove slivers of shelf board.
4. **Measure.** Size comes from the mask's extent, and orientation (upright / flat / square) from its aspect ratio.
5. **Colour.** k-means is run in **CIELAB**, which is perceptually uniform (RGB isn't), to get the dominant colour plus hue angle, chroma and lightness. *Visual weight* = area × darkness × saturation, which the stylist uses for balance.
6. **Shelves.** Items rest on boards, so their bottom edges cluster. Any gap larger than the tolerance starts a new shelf.
7. **OCR (optional).** The script tries Tesseract at 3 rotations × normal/inverted, then queries Open Library for a title and genre.

## Validation checklist (for the write-up)
- [ ] Measure 10–15 items with a tape measure and record measured vs actual W/H. Report the mean and max error.
- [ ] Count detection recall (items found / items on the shelf) and precision.
- [ ] Note the failure cases: touching same-coloured books, glass, plants with gaps, shadows.
