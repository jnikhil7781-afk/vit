"""Pillow-based leaf pathology computer-vision analyzer (PlantVillage 15 classes).

Preprocesses uploaded leaf images to 250x250 RGB (matching Thesis Section 4.5.1),
segments leaf tissue from background, extracts botanical HSV biomarkers and
connected-component lesion morphology (necrotic blotches, pinpoint spots, yellow
chlorosis, interior pale/mold patches, and yellow-halo adjacency), renders an
annotated diagnostic overlay, and scores all 15 PlantVillage classes.

Note: The original cloned repository contains VGG16/MobileNetV1 Keras training
scripts without pretrained .h5/.pkl weights. This runtime module executes real
image-processing pathology analysis calibrated to the same 15-class taxonomy.
"""

from __future__ import annotations

import base64
import colorsys
import io
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

from plant_disease.disease_catalog import DISEASE_CATALOG

ANALYSIS_SIZE = 200
PREVIEW_SIZE = 250


def _median_bg_rgb(img: Image.Image) -> Tuple[int, int, int]:
    """Estimate background color from image border strips."""
    w, h = img.size
    px = img.load()
    rs: List[int] = []
    gs: List[int] = []
    bs: List[int] = []
    for x in range(w):
        for y in (0, 1, 2, h - 1, h - 2, h - 3):
            r, g, b = px[x, y]
            rs.append(r)
            gs.append(g)
            bs.append(b)
    for y in range(h):
        for x in (0, 1, 2, w - 1, w - 2, w - 3):
            r, g, b = px[x, y]
            rs.append(r)
            gs.append(g)
            bs.append(b)
    rs.sort()
    gs.sort()
    bs.sort()
    mid = len(rs) // 2
    return (rs[mid], gs[mid], bs[mid])


def _rgb_dist(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _fit_square(img: Image.Image, size: int, bg_rgb: Tuple[int, int, int]) -> Image.Image:
    """Resize preserving aspect ratio centered on a square canvas."""
    copy = img.copy()
    copy.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), bg_rgb)
    ox = (size - copy.width) // 2
    oy = (size - copy.height) // 2
    canvas.paste(copy, (ox, oy))
    return canvas


def _extract_features_and_overlay(img: Image.Image) -> Tuple[Dict[str, float], str, str]:
    """Run leaf segmentation, HSV biomarker extraction, lesion morphology, and overlay rendering."""
    rgb = img.convert("RGB")
    bg_rgb = _median_bg_rgb(rgb)
    _, bg_s, _ = colorsys.rgb_to_hsv(bg_rgb[0] / 255.0, bg_rgb[1] / 255.0, bg_rgb[2] / 255.0)
    bg_is_neutral = bg_s < 0.16

    work = _fit_square(rgb, ANALYSIS_SIZE, bg_rgb)
    preview = _fit_square(rgb, PREVIEW_SIZE, bg_rgb)

    w, h = work.size
    px = work.load()

    # Pass 1: Foreground leaf mask
    leaf_mask = [[False] * w for _ in range(h)]
    leaf_count = 0
    for y in range(h):
        for x in range(w):
            c = px[x, y]
            r, g, b = c
            hue, sat, val = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            dist = _rgb_dist(c, bg_rgb)
            if bg_is_neutral:
                # Reject neutral gray background & gentle shadows cleanly
                is_fg = (sat >= 0.15 and dist >= 24.0) or (dist >= 48.0 and val < 0.65)
            else:
                is_fg = dist >= 34.0 or (0.14 <= hue <= 0.46 and sat >= 0.18)
            if is_fg:
                leaf_mask[y][x] = True
                leaf_count += 1

    # Fallback ONLY for tight full-frame leaf close-ups with no uniform background (<1.5% detected)
    total_pixels = w * h
    if leaf_count < int(total_pixels * 0.015):
        leaf_count = 0
        for y in range(h):
            for x in range(w):
                r, g, b = px[x, y]
                _, sat, val = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
                if not (sat < 0.06 and (val > 0.94 or val < 0.05)):
                    leaf_mask[y][x] = True
                    leaf_count += 1
        if leaf_count == 0:
            leaf_mask = [[True] * w for _ in range(h)]
            leaf_count = total_pixels

    # Identify interior leaf pixels (2px eroded from background) to avoid gray edge-fringe artifacts
    interior_mask = [[False] * w for _ in range(h)]
    for y in range(2, h - 2):
        for x in range(2, w - 2):
            if leaf_mask[y][x] and (
                leaf_mask[y - 2][x]
                and leaf_mask[y + 2][x]
                and leaf_mask[y][x - 2]
                and leaf_mask[y][x + 2]
            ):
                interior_mask[y][x] = True

    # Compute mean green leaf brightness for local dark-spot contrast detection
    leaf_vals: List[float] = []
    for y in range(h):
        for x in range(w):
            if leaf_mask[y][x]:
                r, g, b = px[x, y]
                leaf_vals.append(max(r, g, b) / 255.0)
    mean_leaf_val = sum(leaf_vals) / max(1, len(leaf_vals))

    # Pass 2: Classify every leaf pixel
    # 0=bg, 1=healthy_green, 2=chlorosis_yellow, 3=necrotic_dark_brown, 4=pale_mold_gray
    cls_grid = [[0] * w for _ in range(h)]
    counts = {1: 0, 2: 0, 3: 0, 4: 0}
    hue_vals: List[float] = []
    xs_fg: List[int] = []
    ys_fg: List[int] = []

    for y in range(h):
        for x in range(w):
            if not leaf_mask[y][x]:
                continue
            xs_fg.append(x)
            ys_fg.append(y)
            r, g, b = px[x, y]
            hue_f, sat, val = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            hue_deg = hue_f * 360.0
            hue_vals.append(hue_deg)

            # Dark necrotic brown / black / water-soaked lesion
            is_dark_brown = (
                (hue_deg < 46.0 or hue_deg > 325.0)
                and val < 0.60
                and (sat >= 0.12 or val < 0.36)
            )
            # Pinpoint dark spots inside bright green leaves (anti-aliased specks)
            is_dark_speck = (
                interior_mask[y][x]
                and val < min(0.32, mean_leaf_val - 0.18)
                and hue_deg < 82.0
            )
            is_blight_olive = (46.0 <= hue_deg <= 68.0 and val < 0.36 and sat < 0.58)

            # Bright chlorotic yellow / yellow-green tissue
            is_yellow = (38.0 <= hue_deg < 66.0 and sat >= 0.25 and val >= 0.42)
            is_pale_yellow_green = (
                66.0 <= hue_deg < 74.0 and sat >= 0.30 and val >= 0.58 and r > g * 0.90
            )

            # Pale / gray-white / velvety mold strictly inside leaf interior (never border anti-aliasing!)
            is_pale_mold = (
                interior_mask[y][x]
                and sat < 0.23
                and 0.40 <= val <= 0.88
            )

            if is_dark_brown or is_dark_speck or is_blight_olive:
                cls_grid[y][x] = 3
                counts[3] += 1
            elif is_yellow or is_pale_yellow_green:
                cls_grid[y][x] = 2
                counts[2] += 1
            elif is_pale_mold:
                cls_grid[y][x] = 4
                counts[4] += 1
            elif 64.0 <= hue_deg <= 165.0:
                cls_grid[y][x] = 1
                counts[1] += 1
            else:
                if val < 0.58:
                    cls_grid[y][x] = 3
                    counts[3] += 1
                else:
                    cls_grid[y][x] = 1
                    counts[1] += 1

    # Pass 3: Connected-component morphology analysis on necrotic lesions (class 3)
    visited = [[False] * w for _ in range(h)]
    component_sizes: List[int] = []
    halo_boundary_total = 0
    halo_boundary_yellow = 0

    for y in range(h):
        for x in range(w):
            if cls_grid[y][x] == 3 and not visited[y][x]:
                q = deque([(x, y)])
                visited[y][x] = True
                comp_pixels: List[Tuple[int, int]] = []
                while q:
                    cx, cy = q.popleft()
                    comp_pixels.append((cx, cy))
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < w and 0 <= ny < h:
                            if cls_grid[ny][nx] == 3 and not visited[ny][nx]:
                                visited[ny][nx] = True
                                q.append((nx, ny))
                if len(comp_pixels) >= 2:
                    component_sizes.append(len(comp_pixels))
                    for cx, cy in comp_pixels:
                        is_border = False
                        sees_yellow = False
                        for dx in (-2, -1, 0, 1, 2):
                            for dy in (-2, -1, 0, 1, 2):
                                nx, ny = cx + dx, cy + dy
                                if 0 <= nx < w and 0 <= ny < h:
                                    nv = cls_grid[ny][nx]
                                    if nv in (1, 2, 4):
                                        is_border = True
                                        if nv == 2:
                                            sees_yellow = True
                        if is_border:
                            halo_boundary_total += 1
                            if sees_yellow:
                                halo_boundary_yellow += 1

    component_sizes.sort(reverse=True)
    significant_lesions = [s for s in component_sizes if s >= 2]
    lesion_count = len(significant_lesions)
    largest_lesion_px = significant_lesions[0] if significant_lesions else 0
    median_lesion_px = (
        significant_lesions[len(significant_lesions) // 2] if significant_lesions else 0
    )
    mean_lesion_px = (
        sum(significant_lesions) / len(significant_lesions) if significant_lesions else 0.0
    )

    healthy_ratio = counts[1] / leaf_count
    chlorosis_ratio = counts[2] / leaf_count
    necrosis_ratio = counts[3] / leaf_count
    pale_mold_ratio = counts[4] / leaf_count
    largest_lesion_ratio = largest_lesion_px / leaf_count
    halo_ratio = (halo_boundary_yellow / halo_boundary_total) if halo_boundary_total > 0 else 0.0

    if len(hue_vals) > 1:
        mean_hue = sum(hue_vals) / len(hue_vals)
        hue_std = math.sqrt(sum((hv - mean_hue) ** 2 for hv in hue_vals) / len(hue_vals))
    else:
        hue_std = 0.0

    if xs_fg and ys_fg:
        bbox_w = max(xs_fg) - min(xs_fg) + 1
        bbox_h = max(ys_fg) - min(ys_fg) + 1
        aspect_ratio = bbox_w / max(1, bbox_h)
        solidity = leaf_count / max(1, bbox_w * bbox_h)
    else:
        aspect_ratio = 1.0
        solidity = 0.5

    features: Dict[str, float] = {
        "leaf_coverage_pct": round(100.0 * leaf_count / total_pixels, 2),
        "healthy_green_pct": round(100.0 * healthy_ratio, 2),
        "chlorosis_yellow_pct": round(100.0 * chlorosis_ratio, 2),
        "necrosis_dark_pct": round(100.0 * necrosis_ratio, 2),
        "pale_mold_pct": round(100.0 * pale_mold_ratio, 2),
        "lesion_count": float(lesion_count),
        "largest_lesion_pct": round(100.0 * largest_lesion_ratio, 2),
        "mean_lesion_px": round(mean_lesion_px, 2),
        "median_lesion_px": float(median_lesion_px),
        "yellow_halo_ratio": round(halo_ratio, 3),
        "hue_std": round(hue_std, 2),
        "aspect_ratio": round(aspect_ratio, 3),
        "solidity": round(solidity, 3),
    }

    # Build annotated 250x250 diagnostic lesion overlay
    overlay = preview.copy()
    ov_px = overlay.load()
    scale_x = w / PREVIEW_SIZE
    scale_y = h / PREVIEW_SIZE
    for py in range(PREVIEW_SIZE):
        sy = min(h - 1, int(py * scale_y))
        for px_i in range(PREVIEW_SIZE):
            sx = min(w - 1, int(px_i * scale_x))
            cat = cls_grid[sy][sx]
            if cat in (2, 3, 4):
                r, g, b = ov_px[px_i, py]
                if cat == 3:  # Crimson highlight for necrotic lesions
                    ov_px[px_i, py] = (
                        int(r * 0.35 + 220 * 0.65),
                        int(g * 0.35 + 38 * 0.65),
                        int(b * 0.35 + 38 * 0.65),
                    )
                elif cat == 2:  # Amber highlight for yellow chlorosis
                    ov_px[px_i, py] = (
                        int(r * 0.55 + 245 * 0.45),
                        int(g * 0.55 + 158 * 0.45),
                        int(b * 0.55 + 11 * 0.45),
                    )
                elif cat == 4:  # Violet highlight for interior pale/mold tissue
                    ov_px[px_i, py] = (
                        int(r * 0.50 + 124 * 0.50),
                        int(g * 0.50 + 58 * 0.50),
                        int(b * 0.50 + 237 * 0.50),
                    )

    buf_orig = io.BytesIO()
    preview.save(buf_orig, format="PNG", optimize=True)
    orig_b64 = "data:image/png;base64," + base64.b64encode(buf_orig.getvalue()).decode("ascii")

    buf_ov = io.BytesIO()
    overlay.save(buf_ov, format="PNG", optimize=True)
    ov_b64 = "data:image/png;base64," + base64.b64encode(buf_ov.getvalue()).decode("ascii")

    return features, orig_b64, ov_b64


def _score_classes(features: Dict[str, float], crop_filter: str = "all") -> List[Tuple[str, float]]:
    """Score the 15 PlantVillage classes from extracted botanical pathology features."""
    green = features["healthy_green_pct"] / 100.0
    yellow = features["chlorosis_yellow_pct"] / 100.0
    necrosis = features["necrosis_dark_pct"] / 100.0
    pale = features["pale_mold_pct"] / 100.0
    lesion_count = features["lesion_count"]
    largest_pct = features["largest_lesion_pct"] / 100.0
    mean_px = features["mean_lesion_px"]
    median_px = features["median_lesion_px"]
    halo = features["yellow_halo_ratio"]
    hue_std = features["hue_std"]
    aspect = features["aspect_ratio"]
    solidity = features["solidity"]

    def gauss(val: float, target: float, sigma: float) -> float:
        return math.exp(-0.5 * ((val - target) / sigma) ** 2)

    raw_scores: Dict[str, float] = {}

    # 1. Healthy classes: overwhelmingly green, virtually zero lesions/chlorosis/mold
    healthy_strength = (
        5.0 * gauss(green, 0.98, 0.07)
        + 3.0 * gauss(necrosis, 0.0, 0.012)
        + 2.5 * gauss(yellow, 0.0, 0.03)
        + 2.0 * gauss(pale, 0.0, 0.025)
        + 1.5 * (1.0 if lesion_count <= 2 else 0.0)
        - 12.0 * max(0.0, necrosis - 0.012)
        - 8.0 * max(0.0, yellow - 0.05)
        - 6.0 * max(0.0, pale - 0.04)
    )
    raw_scores["Tomato_healthy"] = healthy_strength + 0.25
    raw_scores["Potato___healthy"] = healthy_strength + (0.05 if aspect > 1.35 else -0.05)
    raw_scores["Pepper__bell___healthy"] = healthy_strength + (0.05 if solidity > 0.62 else -0.05)

    # 2. Late Blight: large coalescing dark necrotic blotches (high necrosis + high largest_lesion_pct + pale border)
    late_blight_score = (
        4.2 * gauss(necrosis, 0.32, 0.16)
        + 4.5 * gauss(largest_pct, 0.14, 0.08)
        + 2.0 * gauss(pale, 0.08, 0.08)
        + 1.6 * (1.0 if mean_px >= 55.0 else 0.0)
        - 7.0 * max(0.0, 0.09 - necrosis)
        - 6.0 * max(0.0, 0.03 - largest_pct)
        - 4.0 * max(0.0, yellow - 0.35)
    )
    raw_scores["Tomato_Late_blight"] = late_blight_score + 0.22
    raw_scores["Potato___Late_blight"] = late_blight_score

    # 3. Early Blight / Target Spot: multiple distinct medium brown circular lesions with strong yellow halos
    early_blight_score = (
        3.6 * gauss(necrosis, 0.11, 0.06)
        + 3.4 * gauss(halo, 0.85, 0.25)
        + 2.6 * gauss(yellow, 0.14, 0.08)
        + 2.6 * gauss(mean_px, 28.0, 18.0)
        + 2.0 * gauss(lesion_count, 32.0, 22.0)
        - 6.5 * max(0.0, 0.045 - necrosis)
        - 5.0 * max(0.0, largest_pct - 0.06)
        - 5.0 * max(0.0, yellow - 0.35)
    )
    # Compound wide potato leaves typically have aspect > 1.45
    raw_scores["Potato___Early_blight"] = early_blight_score + (0.45 if aspect > 1.40 else 0.05)
    raw_scores["Tomato_Early_blight"] = early_blight_score + (0.20 if aspect <= 1.40 else 0.0)
    raw_scores["Tomato__Target_Spot"] = early_blight_score * 0.85 + 0.4 * gauss(halo, 0.35, 0.2)

    # 4. Bacterial Spot & Septoria Leaf Spot: many small scattered pinpoint dark specks, modest necrosis, small median size
    pinpoint_score = (
        3.4 * gauss(necrosis, 0.025, 0.022)
        + 3.6 * gauss(lesion_count, 28.0, 22.0)
        + 3.0 * gauss(median_px, 5.0, 5.5)
        + 2.4 * gauss(largest_pct, 0.004, 0.008)
        + 1.6 * gauss(green, 0.84, 0.12)
        - 7.0 * max(0.0, 0.005 - necrosis)
        - 6.0 * max(0.0, 6.0 - lesion_count) * 0.35
        - 6.0 * max(0.0, largest_pct - 0.025)
        - 8.0 * max(0.0, yellow - 0.26)
        - 5.0 * max(0.0, necrosis - 0.09)
    )
    # Bell pepper simple ovate leaves have higher solidity (~0.55+) than lobed tomato leaves
    raw_scores["Pepper__bell___Bacterial_spot"] = pinpoint_score + (0.40 if solidity >= 0.54 else 0.05)
    raw_scores["Tomato_Bacterial_spot"] = pinpoint_score + (0.25 if solidity < 0.54 else 0.08)
    raw_scores["Tomato_Septoria_leaf_spot"] = pinpoint_score * 0.88 + 1.4 * gauss(pale, 0.05, 0.04)

    # 5. Tomato Yellow Leaf Curl Virus (TYLCV): dominant bright yellow chlorosis, minimal dark necrosis!
    tylcv_score = (
        5.5 * gauss(yellow, 0.55, 0.22)
        + 3.4 * gauss(necrosis, 0.008, 0.025)
        + 2.0 * gauss(pale, 0.02, 0.05)
        + 1.5 * (1.0 if yellow >= 0.30 else 0.0)
        - 9.0 * max(0.0, 0.24 - yellow)
        - 8.0 * max(0.0, necrosis - 0.05)
    )
    raw_scores["Tomato__Tomato_YellowLeaf__Curl_Virus"] = tylcv_score

    # 6. Tomato Mosaic Virus (ToMV): moderate yellow-green mottling without dark bacterial specks!
    mosaic_score = (
        3.2 * gauss(yellow, 0.18, 0.09)
        + 2.4 * gauss(green, 0.74, 0.14)
        + 2.8 * gauss(necrosis, 0.002, 0.008)
        + 1.6 * (1.0 if lesion_count <= 4 else 0.0)
        + 1.2 * gauss(hue_std, 18.0, 8.0)
        - 8.0 * max(0.0, necrosis - 0.012)
        - 6.0 * max(0.0, 0.08 - yellow)
        - 5.0 * max(0.0, yellow - 0.38)
        - 0.35 * max(0.0, lesion_count - 5.0)
    )
    raw_scores["Tomato__Tomato_mosaic_virus"] = mosaic_score

    # 7. Tomato Leaf Mold: prominent interior pale gray/olive-velvet patches + moderate yellowing
    mold_score = (
        4.6 * gauss(pale, 0.20, 0.10)
        + 2.6 * gauss(yellow, 0.16, 0.10)
        + 1.6 * gauss(necrosis, 0.03, 0.04)
        - 8.0 * max(0.0, 0.08 - pale)
        - 5.0 * max(0.0, necrosis - 0.18)
    )
    raw_scores["Tomato_Leaf_Mold"] = mold_score

    # 8. Spider Mites: fine yellow-bronze stippling + pale bronzing, minimal large necrosis
    mites_score = (
        2.8 * gauss(yellow, 0.22, 0.10)
        + 2.2 * gauss(pale, 0.10, 0.06)
        + 1.8 * gauss(necrosis, 0.015, 0.02)
        - 6.0 * max(0.0, 0.10 - yellow)
        - 6.0 * max(0.0, necrosis - 0.06)
        - 4.0 * max(0.0, yellow - 0.42)
    )
    raw_scores["Tomato_Spider_mites_Two_spotted_spider_mite"] = mites_score

    # Filter by selected crop if requested
    crop_norm = (crop_filter or "all").strip().lower()
    filtered_ids: List[str] = []
    for cls_id, meta in DISEASE_CATALOG.items():
        if crop_norm in ("", "all", "auto"):
            filtered_ids.append(cls_id)
        elif meta["crop"].lower() == crop_norm or crop_norm in meta["crop"].lower():
            filtered_ids.append(cls_id)
    if not filtered_ids:
        filtered_ids = list(DISEASE_CATALOG.keys())

    # Softmax normalization
    max_s = max(raw_scores[cid] for cid in filtered_ids)
    exps = {cid: math.exp((raw_scores[cid] - max_s) * 1.15) for cid in filtered_ids}
    denom = sum(exps.values()) or 1.0
    ranked = sorted(
        [(cid, exps[cid] / denom) for cid in filtered_ids],
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked


def analyze_leaf_image(
    image_source: Any,
    crop_filter: str = "all",
) -> Dict[str, Any]:
    """Analyze an uploaded leaf image (bytes, file-like, or Path) across PlantVillage classes."""
    if isinstance(image_source, (str, Path)):
        img = Image.open(image_source)
    elif isinstance(image_source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_source))
    else:
        img = Image.open(image_source)

    orig_width, orig_height = img.size
    features, orig_b64, overlay_b64 = _extract_features_and_overlay(img)
    ranked = _score_classes(features, crop_filter=crop_filter)

    top_id, top_prob = ranked[0]
    top_meta = DISEASE_CATALOG[top_id]

    affected_pct = round(
        features["necrosis_dark_pct"]
        + features["chlorosis_yellow_pct"] * 0.85
        + features["pale_mold_pct"] * 0.6,
        2,
    )
    if top_meta["is_healthy"] or affected_pct < 4.5:
        severity = "Healthy"
    elif affected_pct < 15.0:
        severity = "Mild"
    elif affected_pct < 32.0:
        severity = "Moderate"
    else:
        severity = "Severe"

    top_predictions = []
    for cid, prob in ranked[:5]:
        meta = DISEASE_CATALOG[cid]
        top_predictions.append({
            "id": cid,
            "display_name": meta["display_name"],
            "crop": meta["crop"],
            "category": meta["category"],
            "is_healthy": meta["is_healthy"],
            "confidence": round(prob, 4),
            "mobilenet_thesis_f1": meta["mobilenet_metrics"]["f1"],
            "vgg16_thesis_f1": meta["vgg16_metrics"]["f1"],
        })

    return {
        "analysis_mode": "HSV Lesion & Morphology Feature Analyzer (PlantVillage 15-Class Taxonomy)",
        "preprocessing": {
            "original_resolution": f"{orig_width}x{orig_height}",
            "normalized_resolution": f"{PREVIEW_SIZE}x{PREVIEW_SIZE}",
            "crop_filter": crop_filter or "all",
        },
        "top_prediction": {
            "id": top_id,
            "display_name": top_meta["display_name"],
            "crop": top_meta["crop"],
            "category": top_meta["category"],
            "is_healthy": top_meta["is_healthy"],
            "confidence": round(top_prob, 4),
            "severity": severity,
            "affected_area_pct": affected_pct,
            "pathogen": top_meta["pathogen"],
            "symptoms": top_meta["symptoms"],
            "favorable_weather": top_meta["favorable_weather"],
            "management": top_meta["management"],
            "mobilenet_thesis_metrics": top_meta["mobilenet_metrics"],
            "vgg16_thesis_metrics": top_meta["vgg16_metrics"],
        },
        "top_predictions": top_predictions,
        "biomarkers": features,
        "images": {
            "preprocessed_png": orig_b64,
            "lesion_overlay_png": overlay_b64,
        },
    }
