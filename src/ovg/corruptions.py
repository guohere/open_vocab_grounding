"""Controlled visual corruptions for robustness & generalizability evaluation.

Models realistic outdoor quarry, industrial worksite, and robotics camera degradations:
  - clean: identity baseline
  - gaussian_blur: defocus / excavator vibration motion blur
  - low_light: dusk / shadow under-exposure + camera sensor shot noise
  - glare_dust: directional sun glare + airborne dust contrast veil
  - occlusion: partial foreground occluder patch (deterministic placement)
  - jpeg_compression: low-bitrate edge/wireless stream compression
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

AVAILABLE_CORRUPTIONS: tuple[str, ...] = (
    "clean",
    "gaussian_blur",
    "low_light",
    "glare_dust",
    "occlusion",
    "jpeg_compression",
)


def apply_corruption(
    image: Image.Image,
    corruption: str,
    severity: int = 2,
    seed: int = 42,
) -> Image.Image:
    """Apply a reproducible visual corruption at severity 1 (mild), 2 (medium), or 3 (hard)."""
    if corruption == "clean" or severity == 0:
        return image.convert("RGB").copy()

    if severity not in (1, 2, 3):
        raise ValueError(f"Severity must be 1, 2, or 3 (or 0 for clean), got {severity}.")

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    rng = np.random.default_rng(seed)

    if corruption == "gaussian_blur":
        ksize = {1: 5, 2: 11, 3: 19}[severity]
        sigma = {1: 1.4, 2: 3.2, 3: 5.5}[severity]
        out = cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        return Image.fromarray(out)

    if corruption == "low_light":
        gamma = {1: 1.8, 2: 2.6, 3: 3.6}[severity]
        scale = {1: 0.72, 2: 0.50, 3: 0.34}[severity]
        noise_std = {1: 5.0, 2: 11.0, 3: 18.0}[severity]
        f = rgb.astype(np.float32) / 255.0
        dark = np.power(np.clip(f, 0.0, 1.0), gamma) * scale * 255.0
        noise = rng.normal(0.0, noise_std, size=rgb.shape).astype(np.float32)
        out = np.clip(dark + noise, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(out)

    if corruption == "glare_dust":
        h, w, _ = rgb.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # Deterministic sun/glare epicenter in upper-middle region
        gx = float(rng.uniform(0.25 * w, 0.75 * w))
        gy = float(rng.uniform(0.10 * h, 0.45 * h))
        rad = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2) / max(w, h)
        glare_strength = {1: 0.35, 2: 0.58, 3: 0.80}[severity]
        dust_alpha = {1: 0.14, 2: 0.28, 3: 0.44}[severity]

        glare = np.exp(-((rad / 0.38) ** 2)) * glare_strength
        dust_color = np.array([218.0, 198.0, 172.0], dtype=np.float32)
        grain = rng.normal(0.0, 8.0 * severity, size=(h, w, 1)).astype(np.float32)

        f = rgb.astype(np.float32)
        hazed = f * (1.0 - dust_alpha) + dust_color * dust_alpha + grain
        glared = hazed + glare[:, :, None] * 255.0
        out = np.clip(glared, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(out)

    if corruption == "occlusion":
        h, w, _ = rgb.shape
        out = rgb.copy()
        num_patches = {1: 2, 2: 4, 3: 6}[severity]
        patch_frac = {1: 0.12, 2: 0.16, 3: 0.21}[severity]
        pw = max(16, int(w * patch_frac))
        ph = max(16, int(h * patch_frac))
        for _ in range(num_patches):
            x0 = int(rng.integers(0, max(1, w - pw)))
            y0 = int(rng.integers(int(0.15 * h), max(int(0.15 * h) + 1, h - ph)))
            shade = int(rng.integers(25, 70))
            out[y0 : y0 + ph, x0 : x0 + pw] = shade
        return Image.fromarray(out)

    if corruption == "jpeg_compression":
        quality = {1: 35, 2: 15, 3: 6}[severity]
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    raise ValueError(
        f"Unknown corruption '{corruption}'. Available: {', '.join(AVAILABLE_CORRUPTIONS)}"
    )
