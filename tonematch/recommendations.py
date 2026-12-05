from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


PALETTE_FILE = Path(__file__).resolve().parent.parent / "data" / "palettes.json"


@lru_cache(maxsize=1)
def _load_palettes() -> dict:
    try:
        with PALETTE_FILE.open(encoding="utf-8") as palette_file:
            palettes = json.load(palette_file)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not load the ToneMatch palettes at {PALETTE_FILE}.") from error
    required = {"Spring", "Summer", "Autumn", "Winter"}
    if not isinstance(palettes, dict) or set(palettes) != required:
        raise ValueError("The palette data must define Spring, Summer, Autumn, and Winter.")
    for season, palette in palettes.items():
        recommended = palette.get("recommended")
        cautious = palette.get("use_with_care")
        if not isinstance(recommended, list) or len(recommended) < 12:
            raise ValueError(f"{season} must include at least 12 recommended colors.")
        if not isinstance(cautious, list) or not cautious:
            raise ValueError(f"{season} must include colors to try with care.")
        for color in recommended + cautious:
            if not isinstance(color.get("hex"), str) or len(color["hex"]) != 7:
                raise ValueError(f"{season} contains a color without a valid HEX code.")
            if not isinstance(color.get("garments"), list) or not color["garments"]:
                raise ValueError(f"{season} contains a color without garment suggestions.")
    return palettes


def get_palette(season: str) -> dict:
    try:
        return _load_palettes()[season]
    except KeyError as error:
        raise ValueError(f"Unknown season: {season}") from error
