"""Zero-Binarization 8-Bit Grayscale Heritage Scan Cleaner for PG-OCR.

Designed for archival Arabic/multilingual print scans (19th-c. print, 1920s letterpress,
1950s newsprint, yellowed/uneven library scans) while strictly preserving 8-bit ink
gradations, faint *harakat* (diacritics), and Arabic *nuqat* (dots):

  1. Auto-gating diagnostics:
     Leaves crisp high-contrast digital/B&W pages and tiny low-res
     scans (`min(H, W) < 900`) untouched when no archival defect
     is detected.
  2. Large-kernel 8-bit background illumination normalization:
     Downscaled morphological closing + Gaussian field smoothing + float32 division
     (with bounded linear contrast recovery only on severely washed-out scans), never
     1-bit Otsu/Sauvola binarization.
  3. *Nuqat*-preserving micro-dust despeckle:
     Builds a dilated text-band protection mask from main glyph bodies (`area >= 26 px`).
     Strictly protects all `>= 3 px` components (3-25 px Arabic dots & *harakat*) near
     text bands; removes only isolated 1-2 px dust specks (with a 2px isolation guard)
     inside text bands on hi-res scans and isolated margin micro-specks outside text bands,
     inpainting with smooth local 8-bit paper tone.
  4. Gentle dark outer scan-border / gutter attenuation:
     Smoothly lifts contiguous dark photocopy/scanner-lid outer borders along the
     outermost `<= 5.5%` page edges toward the local paper brightness without cropping
     or altering interior text.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PageCleanConfig:
    enable_illumination: bool = True
    enable_despeckle: bool = True
    enable_border_attenuation: bool = True
    auto_gate: bool = True

    # Illumination normalization gates & parameters
    target_white: float = 248.0
    bg_median_gate: float = 244.0
    bg_spread_gate: float = 10.0
    bg_std_gate: float = 4.0
    low_contrast_span_gate: float = 155.0
    max_linear_contrast_gain: float = 1.24

    # Crisp digital/B&W fast-passthrough gate
    crisp_bg_min: float = 248.0
    crisp_spread_max: float = 4.0
    crisp_midtone_max: float = 0.015

    # Nuqat-preserving micro-dust despeckle gates & parameters
    min_despeckle_side: int = 900
    min_inband_despeckle_side: int = 1200
    max_inband_speck_area: int = 2
    max_margin_speck_area: int = 8
    min_text_body_area: int = 26
    min_specks_to_apply: int = 8

    # Outer scan-border / gutter attenuation parameters
    border_max_frac: float = 0.055
    border_dark_ratio: float = 0.58
    border_min_coverage: float = 0.60
    border_feather_px: int = 4


@dataclass(frozen=True)
class PageCleanStats:
    skipped_crisp: bool
    applied_border: bool
    applied_illumination: bool
    applied_despeckle: bool
    removed_inband_specks: int
    removed_margin_specks: int
    bg_p85_median: float
    bg_p85_spread: float
    bg_p85_std: float
    midtone_frac: float
    mean_abs_diff: float
    elapsed_ms: float


def _analyze_page_gray(gray: np.ndarray) -> tuple[float, float, float, float, float]:
    """Compute fast illumination, contrast, and midtone diagnostics on a downscaled copy."""
    h, w = gray.shape[:2]
    max_side = max(h, w)
    if max_side > 512:
        scale = 512.0 / float(max_side)
        small = cv2.resize(
            gray,
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray

    sh, sw = small.shape[:2]
    # Ignore outermost 4% edge when estimating paper illumination statistics
    my = max(1, int(sh * 0.04))
    mx = max(1, int(sw * 0.04))
    inner = small[my : max(my + 8, sh - my), mx : max(mx + 8, sw - mx)]
    ih, iw = inner.shape[:2]

    tile_bgs: list[float] = []
    grid = 8
    for r in range(grid):
        r0 = (r * ih) // grid
        r1 = ((r + 1) * ih) // grid
        if r1 <= r0:
            continue
        for c in range(grid):
            c0 = (c * iw) // grid
            c1 = ((c + 1) * iw) // grid
            if c1 <= c0:
                continue
            tile = inner[r0:r1, c0:c1]
            if tile.size >= 16:
                tile_bgs.append(float(np.percentile(tile, 85)))

    if tile_bgs:
        arr_bg = np.asarray(tile_bgs, dtype=np.float32)
        bg_med = float(np.median(arr_bg))
        bg_spread = float(np.percentile(arr_bg, 95) - np.percentile(arr_bg, 5))
        bg_std = float(np.std(arr_bg))
    else:
        bg_med = float(np.percentile(small, 85))
        bg_spread = 0.0
        bg_std = 0.0

    # Measure native midtone fraction without downscale anti-aliasing (strided subsample)
    stride = max(1, max(h, w) // 800)
    sampled = gray[::stride, ::stride]
    midtone_frac = float(((sampled > 40) & (sampled < 215)).mean())
    ink_pixels = sampled[sampled < max(60.0, bg_med - 40.0)]
    ink_med = float(np.median(ink_pixels)) if ink_pixels.size >= 32 else 0.0
    contrast_span = max(0.0, bg_med - ink_med)
    return bg_med, bg_spread, bg_std, midtone_frac, contrast_span


def _attenuate_outer_borders(
    gray: np.ndarray,
    bg_med: float,
    cfg: PageCleanConfig,
) -> tuple[np.ndarray, bool]:
    """Gently lift contiguous dark outer scan borders / photocopy edges toward paper tone."""
    h, w = gray.shape[:2]
    if h < 64 or w < 64:
        return gray, False

    dark_thr = min(140.0, bg_med * cfg.border_dark_ratio)
    paper_val = float(min(252.0, max(210.0, bg_med)))
    max_y = max(4, int(round(h * cfg.border_max_frac)))
    max_x = max(4, int(round(w * cfg.border_max_frac)))
    feather = max(1, int(cfg.border_feather_px))

    def _find_dark_run(strip: np.ndarray, axis_line: int, reverse: bool) -> int:
        # axis_line=1 -> rows (top/bottom); axis_line=0 -> cols (left/right)
        n = strip.shape[0] if axis_line == 1 else strip.shape[1]
        run = 0
        for idx in range(n):
            pos = (n - 1 - idx) if reverse else idx
            line = strip[pos, :] if axis_line == 1 else strip[:, pos]
            cov = float((line < dark_thr).mean())
            med = float(np.median(line))
            if cov >= cfg.border_min_coverage or med < dark_thr:
                run += 1
            else:
                break
        return run if run >= 2 else 0

    top_run = _find_dark_run(gray[:max_y, :], axis_line=1, reverse=False)
    bot_run = _find_dark_run(gray[h - max_y :, :], axis_line=1, reverse=True)
    left_run = _find_dark_run(gray[:, :max_x], axis_line=0, reverse=False)
    right_run = _find_dark_run(gray[:, w - max_x :], axis_line=0, reverse=True)

    if top_run == 0 and bot_run == 0 and left_run == 0 and right_run == 0:
        return gray, False

    out = gray.astype(np.float32, copy=True)

    def _lift_band(region: np.ndarray, ramp: np.ndarray) -> np.ndarray:
        # Only lift pixels darker than paper_val (never darken bright areas)
        target = np.maximum(region, paper_val)
        return region * (1.0 - ramp) + target * ramp

    if top_run > 0:
        end = min(h, top_run + feather)
        ramp = np.ones((end, 1), dtype=np.float32) * 0.92
        if end > top_run:
            ramp[top_run:end, 0] = np.linspace(0.85, 0.0, end - top_run, dtype=np.float32)
        out[:end, :] = _lift_band(out[:end, :], ramp)

    if bot_run > 0:
        start = max(0, h - bot_run - feather)
        n_rows = h - start
        ramp = np.ones((n_rows, 1), dtype=np.float32) * 0.92
        f_len = (h - bot_run) - start
        if f_len > 0:
            ramp[:f_len, 0] = np.linspace(0.0, 0.85, f_len, dtype=np.float32)
        out[start:h, :] = _lift_band(out[start:h, :], ramp)

    if left_run > 0:
        end = min(w, left_run + feather)
        ramp = np.ones((1, end), dtype=np.float32) * 0.92
        if end > left_run:
            ramp[0, left_run:end] = np.linspace(0.85, 0.0, end - left_run, dtype=np.float32)
        out[:, :end] = _lift_band(out[:, :end], ramp)

    if right_run > 0:
        start = max(0, w - right_run - feather)
        n_cols = w - start
        ramp = np.ones((1, n_cols), dtype=np.float32) * 0.92
        f_len = (w - right_run) - start
        if f_len > 0:
            ramp[0, :f_len] = np.linspace(0.0, 0.85, f_len, dtype=np.float32)
        out[:, start:w] = _lift_band(out[:, start:w], ramp)

    return np.clip(out, 0.0, 255.0).astype(np.uint8), True


def _normalize_illumination_8bit(
    gray: np.ndarray,
    contrast_span: float,
    cfg: PageCleanConfig,
) -> np.ndarray:
    """Large-kernel morphological-closing + Gaussian illumination division (strictly 8-bit)."""
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    # Downscale to ~360px short side so large-kernel closing runs in <15ms on CPU
    ds = max(1.0, float(min_dim) / 360.0)
    sw = max(32, int(round(w / ds)))
    sh = max(32, int(round(h / ds)))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA) if ds > 1.05 else gray

    k_size = max(11, int(round(min(sh, sw) * 0.045)) | 1)
    k_size = min(k_size, 31)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small.astype(np.float32), (0, 0), sigmaX=k_size * 0.8)

    bg_field = (
        cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
        if (sh, sw) != (h, w)
        else bg_small
    )
    bg_safe = np.maximum(bg_field, 45.0)
    norm = (gray.astype(np.float32) / bg_safe) * float(cfg.target_white)

    # Gentle bounded linear contrast recovery ONLY for washed-out low-contrast scans (e.g. newsprint),
    # anchored at target_white so faint harakat get clearer rather than clipped.
    if contrast_span < cfg.low_contrast_span_gate and contrast_span > 20.0:
        severity = min(1.0, (cfg.low_contrast_span_gate - contrast_span) / 70.0)
        gain = 1.0 + severity * (cfg.max_linear_contrast_gain - 1.0)
        anchor = float(cfg.target_white)
        norm = anchor - (anchor - norm) * gain

    return np.clip(norm, 0.0, 255.0).astype(np.uint8)


def _despeckle_nuqat_preserving(
    gray: np.ndarray,
    bg_med: float,
    cfg: PageCleanConfig,
) -> tuple[np.ndarray, int, int]:
    """Remove isolated micro-dust specks while strictly protecting 3-25 px Arabic dots/harakat.

    Protection contract:
      - Inside dilated text bands (around any glyph body >= `min_text_body_area` px):
        * ALL components with area >= 3 px are 100% PROTECTED (zero dot/haraka erosion).
        * Only 1-2 px specks on hi-res pages (`min(H, W) >= min_inband_despeckle_side`) that
          are completely isolated (zero dark neighbors in a 5x5 halo) are gently inpainted.
      - Outside text bands (open margins):
        * Isolated dust specks with area <= `max_margin_speck_area` are gently replaced with
          local 8-bit paper tone.
    """
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    if min_dim < cfg.min_despeckle_side:
        return gray, 0, 0

    dark_thr = min(205, max(120, int(round(bg_med * 0.82))))
    dark_mask = (gray < dark_thr).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
    if n_cc <= 2:
        return gray, 0, 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]

    # Scale body threshold gently with resolution
    res_scale = max(0.6, min(2.0, (min_dim / 1500.0) ** 2))
    body_area_thr = max(16, int(round(cfg.min_text_body_area * res_scale)))
    max_margin_area = cfg.max_margin_speck_area if min_dim >= 1400 else min(4, cfg.max_margin_speck_area)

    # 1. Build text-band protection mask from glyph bodies
    is_body = np.zeros(n_cc, dtype=np.uint8)
    body_ids = np.where((areas >= body_area_thr) | (np.maximum(widths, heights) >= 10))[0] + 1
    if body_ids.size == 0:
        return gray, 0, 0
    is_body[body_ids] = 1
    body_mask = is_body[labels]

    # Dilate text bodies generously so all Arabic nuqat & harakat above/below lines sit inside the band
    kx = max(17, int(round(w * 0.014)) | 1)
    ky = max(21, int(round(h * 0.012)) | 1)
    kx = min(kx, 45)
    ky = min(ky, 45)
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kx, ky))
    text_band = cv2.dilate(body_mask, dil_kernel)

    # 2. Identify candidate micro-specks
    allow_inband = min_dim >= cfg.min_inband_despeckle_side
    remove_lut = np.zeros(n_cc, dtype=np.uint8)
    n_inband = 0
    n_margin = 0

    cand_ids = np.where(areas <= max(cfg.max_inband_speck_area, max_margin_area))[0] + 1
    if cand_ids.size == 0:
        return gray, 0, 0

    # Precompute 5x5 dark pixel count to verify strict isolation for 1-2px in-band dust
    if allow_inband:
        dark_5x5 = cv2.boxFilter(dark_mask.astype(np.float32), -1, (5, 5), normalize=False)
    else:
        dark_5x5 = None

    for cid in cand_ids:
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cx = min(w - 1, x0 + bw // 2)
        cy = min(h - 1, y0 + bh // 2)

        in_band = bool(text_band[cy, cx])
        if in_band:
            # STRICTLY protect all 3-25 px Arabic dots & harakat near text bands!
            if not allow_inband or area > cfg.max_inband_speck_area:
                continue
            # Also require strict 5x5 isolation (total dark pixels in 5x5 == component area)
            assert dark_5x5 is not None
            if float(dark_5x5[cy, cx]) > float(area) + 0.5:
                continue
            remove_lut[cid] = 1
            n_inband += 1
        else:
            if area <= max_margin_area and max(bw, bh) <= 5:
                remove_lut[cid] = 1
                n_margin += 1

    if (n_inband + n_margin) < cfg.min_specks_to_apply:
        return gray, 0, 0

    speck_mask = remove_lut[labels].astype(bool)
    # Replace ONLY speck pixels with smooth local 8-bit paper brightness (dilated 5x5 local max/bg)
    bg_local = cv2.dilate(gray, np.ones((5, 5), dtype=np.uint8))
    out = gray.copy()
    out[speck_mask] = bg_local[speck_mask]
    return out, n_inband, n_margin


def clean_heritage_page(
    gray: np.ndarray,
    config: PageCleanConfig | None = None,
) -> tuple[np.ndarray, PageCleanStats]:
    """Clean an 8-bit grayscale heritage scan without binarization.

    Always returns a 2D `uint8` array of identical shape `(H, W)` plus `PageCleanStats`.
    Crisp digital/B&W pages pass through untouched when `config.auto_gate=True`.
    """
    t0 = time.perf_counter()
    cfg = config or PageCleanConfig()
    if gray.ndim != 2:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        else:
            raise ValueError(f"Expected 2D grayscale image, got shape {gray.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    bg_med, bg_spread, bg_std, midtone_frac, contrast_span = _analyze_page_gray(gray)

    # Auto-gate: leave crisp high-contrast digital/B&W pages completely untouched
    is_crisp = (
        cfg.auto_gate
        and bg_med >= cfg.crisp_bg_min
        and bg_spread <= cfg.crisp_spread_max
        and bg_std <= 2.5
        and midtone_frac <= cfg.crisp_midtone_max
    )
    if is_crisp:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return gray, PageCleanStats(
            skipped_crisp=True,
            applied_border=False,
            applied_illumination=False,
            applied_despeckle=False,
            removed_inband_specks=0,
            removed_margin_specks=0,
            bg_p85_median=round(bg_med, 2),
            bg_p85_spread=round(bg_spread, 2),
            bg_p85_std=round(bg_std, 2),
            midtone_frac=round(midtone_frac, 4),
            mean_abs_diff=0.0,
            elapsed_ms=round(dt_ms, 2),
        )

    work = gray
    applied_border = False
    applied_illum = False
    applied_despeckle = False
    n_inband = 0
    n_margin = 0

    # Stage 1: Gentle dark outer scan-border / gutter attenuation
    if cfg.enable_border_attenuation:
        work, applied_border = _attenuate_outer_borders(work, bg_med, cfg)

    # Stage 2: Large-kernel 8-bit background illumination normalization
    needs_illum = (
        not cfg.auto_gate
        or bg_med < cfg.bg_median_gate
        or bg_spread >= cfg.bg_spread_gate
        or bg_std >= cfg.bg_std_gate
    )
    if cfg.enable_illumination and needs_illum:
        work = _normalize_illumination_8bit(work, contrast_span, cfg)
        applied_illum = True
        bg_med_post = float(cfg.target_white)
    else:
        bg_med_post = bg_med

    # Stage 3: Nuqat-preserving micro-dust despeckle
    if cfg.enable_despeckle:
        work, n_inband, n_margin = _despeckle_nuqat_preserving(work, bg_med_post, cfg)
        applied_despeckle = (n_inband + n_margin) > 0

    mad = (
        float(np.abs(work.astype(np.float32) - gray.astype(np.float32)).mean())
        if (applied_border or applied_illum or applied_despeckle)
        else 0.0
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return work, PageCleanStats(
        skipped_crisp=False,
        applied_border=applied_border,
        applied_illumination=applied_illum,
        applied_despeckle=applied_despeckle,
        removed_inband_specks=n_inband,
        removed_margin_specks=n_margin,
        bg_p85_median=round(bg_med, 2),
        bg_p85_spread=round(bg_spread, 2),
        bg_p85_std=round(bg_std, 2),
        midtone_frac=round(midtone_frac, 4),
        mean_abs_diff=round(mad, 3),
        elapsed_ms=round(dt_ms, 2),
    )


def clean_page_gray(
    gray: np.ndarray,
    config: PageCleanConfig | None = None,
) -> np.ndarray:
    """Convenience wrapper returning only the cleaned 8-bit grayscale array."""
    cleaned, _ = clean_heritage_page(gray, config=config)
    return cleaned
