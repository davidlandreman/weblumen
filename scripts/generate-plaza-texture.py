#!/usr/bin/env python3
"""
Generate a high-resolution seamless 1024x1024 architectural courtyard stone-tile PBR stack
(albedo, bump heightfield, roughness) via Vertex AI (gemini-2.5-flash-image) using gcloud auth.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import urllib.request

import numpy as np
from PIL import Image, ImageFilter

PROJECT = "development-499812"
LOCATION = "us-central1"
MODEL = "gemini-2.5-flash-image"

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "public", "textures")

PROMPT = (
    "Full-frame seamless tileable PBR albedo texture of European urban courtyard architectural "
    "limestone and basalt square paving flagstones in a crisp 4x4 grid with recessed weathered "
    "mortar joints, natural chiseled stone surface grain, subtle mineral pitting, slight bevels "
    "along tile edges, warm neutral travertine-gray stone tones. "
    "Strictly perpendicular top-down orthographic view, completely flat even overcast diffuse lighting, "
    "ZERO shadows, ZERO directional highlights, ZERO vignette, ZERO perspective distortion, "
    "100% edge-to-edge full-frame solid coverage, ZERO borders, ZERO frames, ZERO margins."
)


def wrapped_blur(arr: np.ndarray, radius: float) -> np.ndarray:
    pad = int(np.ceil(radius * 3.0))
    if arr.ndim == 2:
        padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="wrap")
        u8 = np.clip(padded * 255.0, 0, 255).astype(np.uint8)
        out = np.asarray(Image.fromarray(u8).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0
        return out[pad:-pad, pad:-pad]
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
    u8 = np.clip(padded, 0, 255).astype(np.uint8)
    out = np.asarray(Image.fromarray(u8).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
    return out[pad:-pad, pad:-pad, :]


def make_seamless_gridded(rgb_f32: np.ndarray) -> np.ndarray:
    """High-pass flatten uneven illumination and softly cross-fade periodic tile edges."""
    # Trim 4% outer margin in case generator added any faint frame artifact
    h, w, _ = rgb_f32.shape
    my, mx = int(h * 0.04), int(w * 0.04)
    cropped = Image.fromarray(np.clip(rgb_f32[my : h - my, mx : w - mx], 0, 255).astype(np.uint8))
    resized = np.asarray(cropped.resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32)

    # Flatten broad illumination gradient so large courtyards never pulse
    low = wrapped_blur(resized, 64.0)
    mean_rgb = resized.mean(axis=(0, 1), keepdims=True)
    flat = np.clip(resized - low + mean_rgb, 0.0, 255.0)

    # Symmetric edge cross-fade band (48 px) so grid lines wrap seamlessly across U and V
    band = 48
    out = flat.copy()
    t = np.linspace(0.0, 1.0, band, dtype=np.float32)
    w_blend = 0.5 * (1.0 - np.cos(np.pi * t))  # smooth cosine 0 -> 1

    # Horizontal seam blend
    left = out[:, :band, :].copy()
    right = out[:, -band:, :].copy()
    for i in range(band):
        a = w_blend[i] * 0.5
        out[:, i, :] = left[:, i, :] * (1.0 - a) + right[:, i, :] * a
        out[:, -band + i, :] = right[:, i, :] * (0.5 + a) + left[:, i, :] * (0.5 - a)

    # Vertical seam blend
    top = out[:band, :, :].copy()
    bot = out[-band:, :, :].copy()
    for i in range(band):
        a = w_blend[i] * 0.5
        out[i, :, :] = top[i, :, :] * (1.0 - a) + bot[i, :, :] * a
        out[-band + i, :, :] = bot[i, :, :] * (0.5 + a) + top[i, :, :] * (0.5 - a)

    return np.clip(out, 0.0, 255.0)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    raw_path = os.path.join(OUT_DIR, "plaza_paver_raw.png")

    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    url = (
        f"https://{LOCATION}-aiplatform.googleapis.com/v1/projects/{PROJECT}/"
        f"locations/{LOCATION}/publishers/google/models/{MODEL}:generateContent"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": PROMPT}]}],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": {"aspectRatio": "1:1"},
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "x-goog-user-project": PROJECT,
        },
        method="POST",
    )
    print("Generating 1024x1024 architectural stone paver texture via Vertex AI...")
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    raw_bytes = None
    for cand in data.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                raw_bytes = base64.b64decode(inline["data"])
                break

    if raw_bytes is None:
        raise RuntimeError(f"Vertex AI returned no image: {json.dumps(data)[:500]}")

    with open(raw_path, "wb") as f:
        f.write(raw_bytes)
    print(f"Saved raw image -> {raw_path} ({len(raw_bytes):,} bytes)")

    raw_img = Image.open(raw_path).convert("RGB")
    seamless = make_seamless_gridded(np.asarray(raw_img, dtype=np.float32))

    # 1. Albedo (1024x1024 JPEG)
    albedo_path = os.path.join(OUT_DIR, "plaza_paver_albedo.jpg")
    Image.fromarray(seamless.astype(np.uint8)).save(albedo_path, quality=92, optimize=True)

    # 2. Multi-scale Bump / Heightfield (1024x1024 lossless PNG)
    # Recessed mortar joints are darker -> low height; chiseled stone tops & mineral grain -> high height
    luma = (0.299 * seamless[:, :, 0] + 0.587 * seamless[:, :, 1] + 0.114 * seamless[:, :, 2]) / 255.0
    broad = wrapped_blur(luma, 5.0)
    medium = wrapped_blur(luma, 1.5)
    # Blend broad tile bevels/grooves (55%) + medium stone undulation (25%) + crisp mineral grit (20%)
    height = 0.55 * broad + 0.25 * medium + 0.20 * luma
    p2, p98 = np.percentile(height, [2.0, 98.0])
    height_norm = np.clip((height - p2) / max(p98 - p2, 1e-4), 0.0, 1.0)
    # Slight gamma curve so recessed joints drop crisply while stone faces hold micro-grain
    height_shaped = np.power(height_norm, 0.85)
    bump_path = os.path.join(OUT_DIR, "plaza_paver_bump.png")
    Image.fromarray((height_shaped * 255.0).astype(np.uint8), mode="L").save(bump_path, optimize=True)

    # 3. Physically calibrated Roughness (1024x1024 PNG):
    # Honed stone faces (~0.42–0.62) catch sunlit/neon sheen vs dead-matte recessed mortar (~0.95)!
    rough = 0.96 - height_shaped * 0.50
    rough = np.clip(rough, 0.38, 0.98)
    rough_path = os.path.join(OUT_DIR, "plaza_paver_roughness.png")
    Image.fromarray((rough * 255.0).astype(np.uint8), mode="L").save(rough_path, optimize=True)

    # Remove raw temporary image so public/textures stays lean
    os.remove(raw_path)
    print(f"Baked seamless PBR stack:\n  {albedo_path}\n  {bump_path}\n  {rough_path}")


if __name__ == "__main__":
    main()
