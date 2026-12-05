from __future__ import annotations


def estimate_undertone(lab: tuple[float, float, float]) -> tuple[str, str]:
    """Estimate undertone from the relative red/green and yellow/blue LAB axes."""
    _, a_axis, b_axis = lab
    difference = b_axis - a_axis
    if difference >= 5:
        return "warm", "The sampled color leans more yellow than red on the LAB color axes."
    if difference <= -5:
        return "cool", "The sampled color leans more red than yellow on the LAB color axes."
    return "neutral", "The sampled LAB color axes are relatively balanced."
