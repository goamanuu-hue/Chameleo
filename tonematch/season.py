from __future__ import annotations


def classify_season(
    lab: tuple[float, float, float], undertone: str
) -> tuple[str, str]:
    """Return a tentative seasonal starting point using undertone and color depth."""
    lightness, a_axis, b_axis = lab
    chroma = (a_axis**2 + b_axis**2) ** 0.5
    if undertone not in {"warm", "cool", "neutral"}:
        raise ValueError("undertone must be warm, cool, or neutral.")

    warm_direction = undertone == "warm" or (
        undertone == "neutral" and b_axis >= a_axis
    )
    if warm_direction:
        if lightness >= 58 and chroma >= 18:
            return "Spring", "The estimate leans warm with relatively light, clear color characteristics."
        return "Autumn", "The estimate leans warm with relatively muted or deeper color characteristics."
    if lightness >= 62 and chroma < 27:
        return "Summer", "The estimate leans cool with relatively light, softer color characteristics."
    return "Winter", "The estimate leans cool with relatively deeper or clearer color characteristics."
