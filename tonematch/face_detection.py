from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import mediapipe as mp
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


class FaceDetectionError(RuntimeError):
    """Raised when a face detector cannot process the supplied image."""


@dataclass(frozen=True)
class FaceRegion:
    index: int
    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray


def _landmarker_model_path() -> Path:
    configured = os.environ.get("TONEMATCH_FACE_MODEL")
    if configured:
        model_path = Path(configured).expanduser()
        if not model_path.is_file():
            raise FaceDetectionError(
                f"The configured MediaPipe model was not found: {model_path}"
            )
        return model_path

    model_path = Path.home() / ".cache" / "tonematch" / "face_landmarker.task"
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        request = Request(MODEL_URL, headers={"User-Agent": "ToneMatch/1.0"})
        with urlopen(request, timeout=30) as response:
            model_bytes = response.read(20_000_001)
        if len(model_bytes) < 100_000 or len(model_bytes) > 20_000_000:
            raise FaceDetectionError(
                "The downloaded MediaPipe model had an unexpected size."
            )
        with tempfile.NamedTemporaryFile(
            dir=model_path.parent, suffix=".task.tmp", delete=False
        ) as temporary_file:
            temporary_file.write(model_bytes)
            temporary_path = Path(temporary_file.name)
        temporary_path.replace(model_path)
    except (OSError, URLError, TimeoutError) as error:
        raise FaceDetectionError(
            "Could not download MediaPipe's face model. Check your internet connection "
            "or set TONEMATCH_FACE_MODEL to a local Face Landmarker model file."
        ) from error
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return model_path


def _detect_with_tasks(
    image_rgb: np.ndarray, max_faces: int
) -> list[list[tuple[float, float]]]:
    model_path = _landmarker_model_path()
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=max_faces,
        min_face_detection_confidence=0.5,
    )
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(image)
    return [
        [(point.x, point.y) for point in face]
        for face in result.face_landmarks
    ]


def detect_faces(image_rgb: np.ndarray, max_faces: int = 5) -> list[FaceRegion]:
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError("Face detection expects a uint8 RGB image.")
    if max_faces < 1:
        raise ValueError("max_faces must be at least one.")
    try:
        if hasattr(mp, "solutions"):
            face_mesh = mp.solutions.face_mesh
            with face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=max_faces,
                refine_landmarks=False,
                min_detection_confidence=0.5,
            ) as detector:
                result = detector.process(image_rgb)
            landmark_sets = [
                [(point.x, point.y) for point in face.landmark]
                for face in (result.multi_face_landmarks or [])
            ]
        else:
            landmark_sets = _detect_with_tasks(image_rgb, max_faces)
    except FaceDetectionError:
        raise
    except (AttributeError, RuntimeError, ValueError) as error:
        raise FaceDetectionError(
            "MediaPipe could not initialize face detection. Check the MediaPipe installation and model configuration."
        ) from error
    if not landmark_sets:
        raise FaceDetectionError(
            "No face was detected. Try a clear, front-facing photo with even lighting."
        )

    height, width = image_rgb.shape[:2]
    faces: list[FaceRegion] = []
    for index, landmarks in enumerate(landmark_sets):
        points = np.asarray(landmarks, dtype=np.float32)
        x0 = max(int(np.floor(points[:, 0].min() * width)), 0)
        y0 = max(int(np.floor(points[:, 1].min() * height)), 0)
        x1 = min(int(np.ceil(points[:, 0].max() * width)), width)
        y1 = min(int(np.ceil(points[:, 1].max() * height)), height)
        if x1 <= x0 or y1 <= y0:
            continue
        faces.append(FaceRegion(index=index, bbox=(x0, y0, x1 - x0, y1 - y0), landmarks=points))
    if not faces:
        raise FaceDetectionError("A face was detected, but its visible region could not be measured.")
    return faces


def draw_face_boxes(
    image_rgb: np.ndarray, faces: list[FaceRegion], selected_index: int | None = None
) -> np.ndarray:
    preview = image_rgb.copy()
    for face in faces:
        x, y, width, height = face.bbox
        color = (181, 138, 90) if face.index == selected_index else (245, 245, 245)
        cv2.rectangle(preview, (x, y), (x + width, y + height), color, 3)
        cv2.putText(
            preview,
            f"Face {face.index + 1}",
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
    return preview
