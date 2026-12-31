#!/usr/bin/env python3
"""CJK orientation detection and hallucination post-processing for `pg-ocr-cjk-v1`.

Provides:
  1. `detect_cjk_orientation_v2`: Dual-pass DBNet++ orientation detection with a
     fast 4-line char-weighted CTC confidence tiebreaker in the ambiguous geometry
     zone, paired with adaptive median-column-width vertical RTL bucketing.
  2. `filter_cjk_page_hallucinations`: Conservative horizontal-page dominant-script
     and graphic-stutter filter that strips cover/figure/border noise while keeping
     vertical book pages and clean prose intact.
"""

from __future__ import annotations

import collections
import re
import statistics
from typing import Any

import cv2
import numpy as np
from PIL import Image

_HAN_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")
_HIRA_RE = re.compile(r"[\u3040-\u309F]")
_KATA_RE = re.compile(r"[\u30A0-\u30FF]")
_HANGUL_RE = re.compile(r"[\uAC00-\uD7AF]")
_NOISE_SYM_RE = re.compile(r"[\u30fb\u3013\u25a1\u25a0\u25aa\u25ab\u25e6\u2022{}|<>~`^]")
_REPEAT_RUN_RE = re.compile(r"(.)\1{4,}")


def _geom_line_score(boxes: list[tuple[float, float, float, float]]) -> float:
    if not boxes:
        return 0.0
    good = [
        b for b in boxes
        if (b[2] - b[0]) >= 2.2 * max(8.0, (b[3] - b[1])) and (b[3] - b[1]) >= 14.0
    ]
    if not good:
        return 0.0
    area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in good)
    return float(area * (len(good) / max(1.0, float(len(boxes)))))


def _score_crops_ctc_confidence(
    img: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    reader: Any,
    max_samples: int = 4,
) -> tuple[float, int, int]:
    """Run top-K candidate crops through `reader.read_lines_with_confidence`."""
    if not boxes:
        return 0.0, 0, 0
    wh, ww = img.shape[:2]
    cands = [
        b for b in boxes
        if (b[2] - b[0]) >= 1.8 * max(10.0, (b[3] - b[1]))
        and (b[3] - b[1]) >= 14.0
        and (b[2] - b[0]) >= 45.0
    ]
    if not cands:
        cands = [
            b for b in boxes
            if (b[2] - b[0]) >= 1.15 * max(10.0, (b[3] - b[1]))
            and (b[3] - b[1]) >= 14.0
            and (b[2] - b[0]) >= 30.0
        ]
    if not cands:
        return 0.0, 0, 0

    cands.sort(key=lambda b: -(min(b[2] - b[0], 18.0 * max(12.0, b[3] - b[1]))))
    picked = cands[:max_samples]

    crops: list[Image.Image] = []
    for x0, y0, x1, y1 in picked:
        bh = y1 - y0
        py = max(3, int(bh * 0.12))
        px = max(4, int(bh * 0.15))
        cx0, cy0 = max(0, int(x0) - px), max(0, int(y0) - py)
        cx1, cy1 = min(ww, int(x1) + px), min(wh, int(y1) + py)
        crop = img[cy0:cy1, cx0:cx1]
        if crop.size > 0 and crop.shape[0] >= 10 and crop.shape[1] >= 20:
            crops.append(Image.fromarray(crop).convert("L"))
    if not crops:
        return 0.0, 0, 0

    texts, confs = reader.read_lines_with_confidence(crops, batch_size=min(4, len(crops)))
    line_scores: list[tuple[float, int]] = []
    total_chars = 0
    n_good = 0
    for txt, conf in zip(texts, confs):
        s = (txt or "").strip()
        non_ws = s.replace(" ", "")
        if len(non_ws) < 2:
            continue
        n_kana = len(_HIRA_RE.findall(non_ws)) + len(_KATA_RE.findall(non_ws))
        n_hangul = len(_HANGUL_RE.findall(non_ws))
        n_noise = len(_NOISE_SYM_RE.findall(non_ws))
        n_tot = len(non_ws)

        penalty = 1.0
        if n_hangul >= 1 and n_kana >= 1:
            penalty *= 0.50
        if n_noise / n_tot > 0.18:
            penalty *= 0.60
        if _REPEAT_RUN_RE.search(non_ws):
            penalty *= 0.55
        eff_conf = float(conf) * penalty
        total_chars += n_tot
        if eff_conf >= 0.72 and n_tot >= 3:
            n_good += 1
        line_scores.append((eff_conf, n_tot))

    if not line_scores:
        return 0.0, 0, 0

    w_sum = sum(sc * ch for sc, ch in line_scores)
    ch_sum = max(1, sum(ch for _, ch in line_scores))
    weighted_conf = w_sum / ch_sum
    cov_factor = 0.55 + 0.45 * min(1.0, total_chars / 18.0) * (0.75 + 0.25 * min(1.0, len(cands) / 4.0))
    return float(weighted_conf * cov_factor), total_chars, n_good


def _order_vertical_boxes_adaptive(
    boxes_r: list[tuple[float, float, float, float]],
    ih: int,
    iw: int,
) -> list[dict[str, Any]]:
    """Map 90°-CCW rotated boxes back to original page coordinates and order right-to-left (`-x`)."""
    if not boxes_r:
        return []

    items: list[dict[str, Any]] = []
    col_widths: list[float] = []
    for rx0, ry0, rx1, ry1 in boxes_r:
        ox0 = max(0.0, float(iw - 1) - float(ry1))
        ox1 = min(float(iw), float(iw - 1) - float(ry0))
        oy0 = max(0.0, float(rx0))
        oy1 = min(float(ih), float(rx1))
        cw = ox1 - ox0
        ch = oy1 - oy0
        if cw < 6.0 or ch < 12.0:
            continue
        col_widths.append(cw)
        items.append({
            "work_box": (float(rx0), float(ry0), float(rx1), float(ry1)),
            "orig_box": (ox0, oy0, ox1, oy1),
            "xc": 0.5 * (ox0 + ox1),
            "y0": oy0,
        })
    if not items:
        return []

    med_cw = float(statistics.median(col_widths)) if col_widths else 32.0
    pitch = max(18.0, min(64.0, 0.55 * med_cw))
    items.sort(key=lambda it: (-round(it["xc"] / pitch), it["y0"]))
    return [{"work_box": it["work_box"], "orig_box": it["orig_box"]} for it in items]


def detect_cjk_orientation_v2(
    gray: np.ndarray,
    line_det: Any,
    reader: Any | None = None,
    orientation: str = "auto",
) -> dict[str, Any]:
    """Dual-pass DBNet++ + CTC orientation tiebreaker + adaptive vertical RTL bucketing."""
    ih, iw = gray.shape[:2]
    boxes_u = line_det.detect(gray) if orientation in ("auto", "horizontal") else []
    rot = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
    boxes_r = line_det.detect(rot) if orientation in ("auto", "vertical") else []

    sc_u = _geom_line_score(boxes_u)
    sc_r = _geom_line_score(boxes_r)
    geom_vert = sc_r > sc_u * 1.15

    ctc_u = ctc_r = None
    used_tiebreaker = False

    if orientation == "vertical":
        use_vertical = True
    elif orientation == "horizontal":
        use_vertical = False
    elif reader is not None and len(boxes_u) > 0 and len(boxes_r) > 0:
        ratio = sc_r / max(1.0, sc_u)
        if ratio > 3.50 and sc_r >= 50_000.0:
            use_vertical = True
        elif ratio < 0.02 and sc_u >= 150_000.0:
            use_vertical = False
        else:
            used_tiebreaker = True
            ctc_u, ch_u, ng_u = _score_crops_ctc_confidence(gray, boxes_u, reader, max_samples=4)
            ctc_r, ch_r, ng_r = _score_crops_ctc_confidence(rot, boxes_r, reader, max_samples=4)
            if geom_vert:
                use_vertical = not (ctc_u >= 0.72 and ctc_u > ctc_r + 0.14)
            else:
                margin = 0.12 if ratio >= 0.25 else 0.18
                min_conf = 0.80 if ratio >= 0.25 else 0.82
                use_vertical = (ctc_r >= min_conf and ctc_r > ctc_u + margin and ng_r >= 2)
    else:
        use_vertical = geom_vert

    if use_vertical:
        ordered = _order_vertical_boxes_adaptive(boxes_r, ih, iw)
        return {
            "orientation": "vertical_rot90ccw",
            "score_horizontal": round(sc_u, 2),
            "score_vertical": round(sc_r, 2),
            "ctc_conf_horizontal": round(ctc_u, 4) if ctc_u is not None else None,
            "ctc_conf_vertical": round(ctc_r, 4) if ctc_r is not None else None,
            "used_tiebreaker": used_tiebreaker,
            "work_image": rot,
            "items": ordered,
        }

    ordered_h = [
        {"work_box": (float(x0), float(y0), float(x1), float(y1)), "orig_box": (float(x0), float(y0), float(x1), float(y1))}
        for x0, y0, x1, y1 in sorted(boxes_u, key=lambda b: (round(b[1] / 24.0), b[0]))
    ]
    return {
        "orientation": "horizontal",
        "score_horizontal": round(sc_u, 2),
        "score_vertical": round(sc_r, 2),
        "ctc_conf_horizontal": round(ctc_u, 4) if ctc_u is not None else None,
        "ctc_conf_vertical": round(ctc_r, 4) if ctc_r is not None else None,
        "used_tiebreaker": used_tiebreaker,
        "work_image": gray,
        "items": ordered_h,
    }


def filter_cjk_page_hallucinations(markdown: str, *, orientation: str = "horizontal") -> tuple[str, int]:
    """Dominant-script and graphic-stutter hallucination filter for horizontal CJK pages."""
    if not markdown or not markdown.strip() or orientation != "horizontal":
        return markdown, 0

    lines = markdown.splitlines()
    body_text = "\n".join(
        ln for ln in lines
        if not ln.strip().startswith(("<table", "</table", "<tr", "$$"))
    )
    n_han = len(_HAN_RE.findall(body_text))
    n_kana = len(_HIRA_RE.findall(body_text)) + len(_KATA_RE.findall(body_text))
    n_hangul = len(_HANGUL_RE.findall(body_text))
    n_cjk = n_han + n_kana + n_hangul

    is_zh_dominant = (n_han >= 8 and n_cjk >= 10 and (n_hangul / n_cjk) < 0.08 and (n_kana / n_cjk) < 0.08)
    is_ja_dominant = (n_kana >= 15 and n_cjk >= 25 and (n_hangul / n_cjk) < 0.03)
    is_ko_dominant = (n_hangul >= 15 and n_cjk >= 25 and (n_kana / n_cjk) < 0.03)

    kept: list[str] = []
    dropped = 0
    in_table = False

    for ln in lines:
        s = ln.strip()
        if s.startswith("<table"):
            in_table = True
        if in_table or s.startswith("$$") or not s:
            kept.append(ln)
            if s.endswith("</table>") or "</table>" in s:
                in_table = False
            continue

        non_ws_str = s.replace(" ", "")
        non_ws = max(1, len(non_ws_str))
        lh = len(_HAN_RE.findall(non_ws_str))
        lk = len(_HIRA_RE.findall(non_ws_str)) + len(_KATA_RE.findall(non_ws_str))
        lko = len(_HANGUL_RE.findall(non_ws_str))
        lnoise = len(_NOISE_SYM_RE.findall(non_ws_str))

        top_ch, top_cnt = collections.Counter(non_ws_str).most_common(1)[0]
        is_stutter = (
            non_ws >= 8
            and (top_cnt / non_ws) >= 0.55
            and top_ch not in (".", "-", "_", "=", "0", "1", "\u2500", "\u2014", "\u2026")
        )
        is_cross_soup = (
            lko >= 2 and lk >= 2 and (lko + lk + lnoise) / non_ws >= 0.45 and non_ws >= 5
        )
        is_zh_alien = (
            is_zh_dominant
            and non_ws >= 4
            and (
                ((lko + lk + lnoise) / non_ws >= 0.50 and (lko + lk) >= 2)
                or (lko >= 2 and lh == 0 and non_ws <= 18)
                or (lk >= 3 and lh == 0 and non_ws <= 18)
            )
        )
        is_ja_alien = is_ja_dominant and non_ws >= 4 and lko >= 3 and (lko / non_ws) >= 0.55
        is_ko_alien = is_ko_dominant and non_ws >= 4 and lk >= 3 and (lk / non_ws) >= 0.55

        if is_stutter or is_cross_soup or is_zh_alien or is_ja_alien or is_ko_alien:
            dropped += 1
            continue
        kept.append(ln)

    return "\n".join(kept), dropped
