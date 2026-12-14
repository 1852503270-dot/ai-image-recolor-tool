"""Local recolor engine (no API key, pure OpenCV).

Two modes:
- base  Recolor the fabric base color only: H/S replacement inside the hue
        window of the garment's dominant color, luminance (V) fully preserved.
        Prints whose hue differs from the base color are automatically
        unaffected.
- full  Tint the whole garment: detect the background, then re-color the
        entire foreground while preserving luminance structure (= preserves
        print design and fold detail). Base color and prints both move into
        the target color family.

Background support: white / solid color / transparent, auto-detected via
edge-connected components (so white regions ON the garment are not eaten).
"""
import cv2
import numpy as np


# ---------------- color utilities ----------------

def hex_to_rgb(h: str):
    h = (h or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        raise ValueError(f"invalid color value: #{h}")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb_to_hsv_cv(r, g, b):
    """RGB(0-255) -> cv2 HSV (H 0-179, S 0-255, V 0-255)"""
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
    return float(hsv[0]), float(hsv[1]), float(hsv[2])


def _lum(rgb_img_f):
    """Perceived luminance of an RGB float image, 0-1."""
    return rgb_img_f[..., 0] * 0.299 + rgb_img_f[..., 1] * 0.587 + rgb_img_f[..., 2] * 0.114


def _blend_hue(h0, h1, t):
    """Interpolate hue along the shortest path to avoid the 179/0 wraparound."""
    d = ((h1 - h0 + 90.0) % 180.0) - 90.0
    return (h0 + d * t) % 180.0


def _feather(mask, ksize=9):
    m = cv2.GaussianBlur(mask.astype(np.float32), (ksize, ksize), 0)
    return np.clip(m * 1.35, 0.0, 1.0)


# ---------------- background detection ----------------

def detect_background(bgr: np.ndarray, bg_hex: str = None) -> np.ndarray:
    """Return a bool mask, True = background. Supports transparent / white /
    solid-color backgrounds."""
    h, w = bgr.shape[:2]
    bg = np.zeros((h, w), bool)
    if bgr.shape[2] == 4:
        bg |= bgr[..., 3] < 16
        bgr = bgr[..., :3]

    def _find_from_candidate(cand: np.ndarray) -> np.ndarray:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
        out = np.zeros((h, w), bool)
        for i in range(1, n):
            x, y, ww, hh, area = stats[i]
            if area < h * w * 0.004:
                continue
            if x == 0 or y == 0 or x + ww >= w or y + hh >= h:  # large blob touching the border = background
                out |= labels == i
        return out

    if bg_hex:
        t = np.array(hex_to_rgb(bg_hex)[::-1], np.float32)  # rgb->bgr
        cand = np.linalg.norm(bgr.astype(np.float32) - t[None, None, :], axis=2) <= 60
        bg |= _find_from_candidate(cand)
        return bg

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white_cand = (hsv[..., 2] >= 232) & (hsv[..., 1] <= 32)
    bg |= _find_from_candidate(white_cand)

    if bg.mean() < 0.05:  # not a typical white background -> try the dominant corner color (solid background)
        corners = np.stack([
            bgr[:50, :50].reshape(-1, 3), bgr[:50, -50:].reshape(-1, 3),
            bgr[-50:, :50].reshape(-1, 3), bgr[-50:, -50:].reshape(-1, 3),
        ])
        c0 = np.median(corners.reshape(-1, 3), axis=0).astype(np.float32)
        cand2 = np.linalg.norm(bgr.astype(np.float32) - c0[None, None, :], axis=2) <= 55
        bg |= _find_from_candidate(cand2)
    return bg


# ---------------- dominant hue ----------------

def auto_main_hue(bgr: np.ndarray, fg_mask: np.ndarray):
    """Dominant hue of saturated foreground pixels (cv2 H 0-179); None on failure."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0].astype(np.int32), hsv[..., 1], hsv[..., 2]
    sel = fg_mask & (S > 60) & (V > 40) & (V < 245)
    if int(sel.sum()) < 80:
        sel = fg_mask & (S > 30) & (V > 30)
    if int(sel.sum()) < 80:
        return None
    hist = np.bincount(H[sel], minlength=180).astype(np.float32)
    k = np.array([1, 2, 3, 2, 1], np.float32)
    hist_s = np.convolve(np.concatenate([hist[-2:], hist, hist[:2]]), k, "same")[2:-2]
    return float(np.argmax(hist_s))


# ---------------- the two recolor modes ----------------

def recolor_base_only(bgr: np.ndarray, target_hex: str, src_hex: str = None,
                      tolerance: int = 18, fg_mask: np.ndarray = None) -> np.ndarray:
    """Base color only: H/S replacement inside the hue window, V (lighting) fully kept."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    if src_hex:
        src_h = rgb_to_hsv_cv(*hex_to_rgb(src_hex))[0]
    else:
        src_h = auto_main_hue(bgr, fg_mask if fg_mask is not None else np.ones(H.shape, bool))
        if src_h is None:
            raise ValueError("could not auto-detect the garment's dominant color (low-saturation "
                             "garment); use full-garment mode or set the source color manually")

    th, ts, _ = rgb_to_hsv_cv(*hex_to_rgb(target_hex))
    ang = np.abs(((H - src_h + 90.0) % 180.0) - 90.0)
    mask = (ang <= tolerance) & (S > 35) & (V > 25)
    if fg_mask is not None:
        mask &= fg_mask
    if not mask.any():
        raise ValueError("no matching base-color pixels found (try a larger "
                         "tolerance or set the source color manually)")

    m = _feather(mask)
    H_new = _blend_hue(H, np.full_like(H, th), m)
    S_new = S + (ts - S) * m
    out_hsv = np.stack([H_new, np.clip(S_new, 0, 255), V], axis=-1).astype(np.uint8)
    return cv2.cvtColor(out_hsv, cv2.COLOR_HSV2BGR)


def recolor_tint(bgr: np.ndarray, target_hex: str, fg_mask: np.ndarray,
                 highlight_blend: float = 0.35) -> np.ndarray:
    """Full garment: keep luminance structure, tint the whole foreground into
    the target color family (prints follow the tint)."""
    rgb_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = np.array(hex_to_rgb(target_hex), np.float32) / 255.0
    tV = float(_lum(t[None, None, :])[0, 0])
    V = _lum(rgb_f)
    scale = np.clip(V / max(tV, 0.02), 0.0, 1.7)
    tinted = t[None, None, :] * scale[..., None]
    hi = np.clip((V - 0.72) / 0.28, 0.0, 1.0) * float(highlight_blend)  # whitish highlights keep the fabric feel
    tinted = tinted * (1.0 - hi[..., None]) + hi[..., None]
    m = _feather(fg_mask, 7)
    out = rgb_f * (1.0 - m[..., None]) + tinted * m[..., None]
    return cv2.cvtColor(np.clip(out * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


# ---------------- unified entry ----------------

def recolor(bgr: np.ndarray, mode: str, target_hex: str, src_hex: str = None,
            tolerance: int = 18, bg_hex: str = None, highlight_blend: float = 0.35) -> np.ndarray:
    if bgr.shape[2] == 4:  # flatten alpha onto white
        alpha = bgr[..., 3:4].astype(np.float32) / 255.0
        white = np.full_like(bgr[..., :3], 255, np.uint8)
        bgr3 = (bgr[..., :3] * alpha + white * (1 - alpha)).astype(np.uint8)
    else:
        bgr3 = bgr
    fg = ~detect_background(bgr3, bg_hex)
    if mode == "base":
        return recolor_base_only(bgr3, target_hex, src_hex, tolerance, fg)
    elif mode == "full":
        return recolor_tint(bgr3, target_hex, fg, highlight_blend)
    raise ValueError(f"unknown mode: {mode}")
