from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import KMeans

from tonematch.face_detection import FaceRegion


class SkinAnalysisError(RuntimeError):
    """Raised when a representative skin color cannot be estimated."""


@dataclass(frozen=True)
class SkinAnalysis:
    rgb: tuple[int, int, int]
    hex_code: str
    lab: tuple[float, float, float]
    hsv: tuple[float, float, float]
    pixel_count: int
    face_count: int
    quality_warnings: list[str]


def _region_pixels(image_rgb: np.ndarray, face: FaceRegion) -> np.ndarray:
    x, y, width, height = face.bbox
    regions = (
        (0.32, 0.13, 0.68, 0.29),  # Central forehead, below the hairline.
        (0.16, 0.49, 0.39, 0.67),  # Left cheek, below the eye socket.
        (0.61, 0.49, 0.84, 0.67),  # Right cheek, below the eye socket.
    )
    height_px, width_px = image_rgb.shape[:2]
    samples: list[np.ndarray] = []
    for left, top, right, bottom in regions:
        x0, x1 = int(x + left * width), int(x + right * width)
        y0, y1 = int(y + top * height), int(y + bottom * height)
        x0, x1 = max(x0, 0), min(x1, width_px)
        y0, y1 = max(y0, 0), min(y1, height_px)
        if x1 > x0 and y1 > y0:
            samples.append(image_rgb[y0:y1, x0:x1].reshape(-1, 3))
    if not samples:
        return np.empty((0, 3), dtype=np.uint8)
    return np.concatenate(samples, axis=0)


def _representative_rgb(pixels: np.ndarray) -> tuple[tuple[int, int, int], int]:
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    # Broad validity checks reject near-black shadows and clipped highlights without
    # assuming one skin hue or excluding low-saturation skin.
    valid = (
        (hsv[:, 2] >= 30)
        & (hsv[:, 2] <= 252)
        & (lab[:, 1] >= 82)
        & (lab[:, 1] <= 190)
        & (lab[:, 2] >= 82)
        & (lab[:, 2] <= 195)
    )
    filtered = pixels[valid]
    if len(filtered) < 25:
        raise SkinAnalysisError(
            "Too few usable skin pixels were found. Try a closer, sharper photo with softer, even lighting."
        )

    sample = filtered
    if len(sample) > 5000:
        indices = np.linspace(0, len(sample) - 1, 5000, dtype=np.int32)
        sample = sample[indices]
    if len(sample) >= 60 and len(np.unique(sample, axis=0)) > 1:
        model = KMeans(n_clusters=2, n_init=5, random_state=42)
        labels = model.fit_predict(sample.astype(np.float32))
        counts = np.bincount(labels, minlength=2)
        dominant = sample[labels == int(np.argmax(counts))]
    else:
        dominant = sample
    median = np.median(dominant, axis=0).round().astype(np.uint8)
    return tuple(int(channel) for channel in median), len(filtered)


def analyze_skin(
    image_rgb: np.ndarray, face: FaceRegion, face_count: int
) -> SkinAnalysis:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("Skin analysis expects a uint8 RGB image.")
    if face_count < 1:
        raise ValueError("face_count must be at least one.")

    raw_pixels = _region_pixels(image_rgb, face)
    rgb, pixel_count = _representative_rgb(raw_pixels)
    color = np.array([[rgb]], dtype=np.uint8)
    lab_encoded = cv2.cvtColor(color, cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    hsv_encoded = cv2.cvtColor(color, cv2.COLOR_RGB2HSV)[0, 0].astype(float)
    lab = (
        float(lab_encoded[0] * 100.0 / 255.0),
        float(lab_encoded[1] - 128.0),
        float(lab_encoded[2] - 128.0),
    )
    hsv = (
        float(hsv_encoded[0] * 2.0),
        float(hsv_encoded[1] * 100.0 / 255.0),
        float(hsv_encoded[2] * 100.0 / 255.0),
    )

    warnings: list[str] = []
    _, _, width, height = face.bbox
    if min(width, height) < 120:
        warnings.append("The face appears small in this image, so color and detail estimates may be less reliable.")
    x, y, width, height = face.bbox
    face_crop = image_rgb[y : y + height, x : x + width]
    if face_crop.size:
        gray_face = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
        sharpness = cv2.Laplacian(gray_face, cv2.CV_64F).var()
        if sharpness < 20:
            warnings.append("The face looks soft or out of focus; finer color details may be less reliable.")
    if pixel_count:
        luminance = cv2.cvtColor(
            np.asarray(rgb, dtype=np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2GRAY
        ).item()
        if luminance < 55:
            warnings.append("The sampled skin is quite dark in the image; low light may affect its estimated color.")
        elif luminance > 220:
            warnings.append("The sampled skin is very bright; strong light or overexposure may affect its estimated color.")
        if pixel_count < 100:
            warnings.append("Only a small number of usable skin pixels were found; treat the result cautiously.")

    return SkinAnalysis(
        rgb=rgb,
        hex_code="#{:02X}{:02X}{:02X}".format(*rgb),
        lab=lab,
        hsv=hsv,
        pixel_count=pixel_count,
        face_count=face_count,
        quality_warnings=warnings,
    )
