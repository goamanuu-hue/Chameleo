from __future__ import annotations

import io
import unittest

import numpy as np
from PIL import Image

from app import decode_image
from tonematch.face_detection import FaceRegion
from tonematch.recommendations import get_palette
from tonematch.season import classify_season
from tonematch.skin_analysis import SkinAnalysisError, analyze_skin
from tonematch.undertone import estimate_undertone


class UndertoneTests(unittest.TestCase):
    def test_estimates_each_undertone_from_lab_axes(self) -> None:
        self.assertEqual(estimate_undertone((60, 10, 20))[0], "warm")
        self.assertEqual(estimate_undertone((60, 20, 10))[0], "cool")
        self.assertEqual(estimate_undertone((60, 15, 17))[0], "neutral")


class SeasonTests(unittest.TestCase):
    def test_returns_a_tentative_season_for_each_direction(self) -> None:
        self.assertEqual(classify_season((70, 18, 24), "warm")[0], "Spring")
        self.assertEqual(classify_season((48, 18, 24), "warm")[0], "Autumn")
        self.assertEqual(classify_season((70, 12, 14), "cool")[0], "Summer")
        self.assertEqual(classify_season((45, 16, 19), "cool")[0], "Winter")

    def test_rejects_unknown_undertone(self) -> None:
        with self.assertRaises(ValueError):
            classify_season((60, 15, 17), "golden")


class PaletteTests(unittest.TestCase):
    def test_each_palette_has_clothing_suggestions_and_careful_colors(self) -> None:
        for season in ("Spring", "Summer", "Autumn", "Winter"):
            with self.subTest(season=season):
                palette = get_palette(season)
                self.assertGreaterEqual(len(palette["recommended"]), 12)
                self.assertTrue(palette["use_with_care"])
                self.assertTrue(
                    all(color["garments"] for color in palette["recommended"])
                )
                self.assertTrue(
                    all(color["hex"].startswith("#") for color in palette["recommended"])
                )
                for garment in ("Dress", "Shirt", "T-shirt", "Trousers", "Jacket"):
                    self.assertGreaterEqual(
                        sum(
                            garment in color["garments"]
                            for color in palette["recommended"]
                        ),
                        3,
                        f"{season} needs at least three {garment} suggestions",
                    )

    def test_unknown_palette_is_reported(self) -> None:
        with self.assertRaises(ValueError):
            get_palette("Monsoon")


class SkinAnalysisTests(unittest.TestCase):
    def test_uniform_face_region_produces_expected_representative_color(self) -> None:
        image = np.full((220, 220, 3), (180, 130, 100), dtype=np.uint8)
        face = FaceRegion(
            index=0,
            bbox=(20, 20, 180, 180),
            landmarks=np.empty((0, 2), dtype=np.float32),
        )

        result = analyze_skin(image, face, face_count=1)

        self.assertEqual(result.rgb, (180, 130, 100))
        self.assertEqual(result.hex_code, "#B48264")
        self.assertGreaterEqual(result.pixel_count, 100)

    def test_rejects_regions_without_usable_pixels(self) -> None:
        image = np.zeros((220, 220, 3), dtype=np.uint8)
        face = FaceRegion(
            index=0,
            bbox=(20, 20, 180, 180),
            landmarks=np.empty((0, 2), dtype=np.float32),
        )

        with self.assertRaises(SkinAnalysisError):
            analyze_skin(image, face, face_count=1)


class ImageValidationTests(unittest.TestCase):
    def test_decodes_supported_image_formats(self) -> None:
        for image_format in ("PNG", "JPEG"):
            with self.subTest(image_format=image_format):
                encoded = io.BytesIO()
                Image.new("RGB", (80, 80), (140, 110, 90)).save(
                    encoded, format=image_format
                )
                decoded = decode_image(encoded.getvalue())
                self.assertEqual(decoded.shape, (80, 80, 3))

    def test_rejects_other_image_formats_and_tiny_photos(self) -> None:
        gif = io.BytesIO()
        Image.new("RGB", (80, 80)).save(gif, format="GIF")
        with self.assertRaisesRegex(ValueError, "JPG, JPEG, or PNG"):
            decode_image(gif.getvalue())

        tiny = io.BytesIO()
        Image.new("RGB", (40, 40)).save(tiny, format="PNG")
        with self.assertRaisesRegex(ValueError, "at least 80"):
            decode_image(tiny.getvalue())


if __name__ == "__main__":
    unittest.main()
