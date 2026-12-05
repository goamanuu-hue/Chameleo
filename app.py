from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from tonematch.face_detection import FaceDetectionError, FaceRegion, detect_faces, draw_face_boxes
from tonematch.recommendations import get_palette
from tonematch.season import classify_season
from tonematch.skin_analysis import SkinAnalysisError, analyze_skin
from tonematch.undertone import estimate_undertone


st.set_page_config(
    page_title="ToneMatch | Personal Color Analyzer",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CREAM = "#F8F5F0"
INK = "#30251F"
GOLD = "#80592F"
MUTED_INK = "#5D5148"


def apply_styles() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');
        :root {{ --cream: {CREAM}; --ink: {INK}; --muted-ink: {MUTED_INK}; --gold: {GOLD}; }}
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background: var(--cream);
            color: var(--ink);
        }}
        [data-testid="stHeader"] {{ background: rgba(248,245,240,.96); }}
        [data-testid="stSidebar"] {{ background: #EEE8DF; border-right: 1px solid #D8CFC3; }}
        body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
        [data-testid="stSidebar"], [data-testid="stMarkdownContainer"],
        [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"],
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"],
        h1, h2, h3, h4, h5, h6, p, label, li, summary, strong, small {{
            color: var(--ink);
        }}
        h1, h2, h3, h4, h5, h6 {{ font-family: 'Playfair Display', Georgia, serif; }}
        p, label, .stMarkdown {{ font-family: 'DM Sans', sans-serif; }}
        .eyebrow {{ color: var(--gold); font-size: .76rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }}
        .hero {{ padding: 2rem 0 1.2rem; }}
        .hero h1 {{ font-size: clamp(2.5rem, 5vw, 4.5rem); line-height: 1.02; margin: .4rem 0 1rem; }}
        .hero p {{ color: var(--muted-ink); font-size: 1.12rem; max-width: 720px; }}
        .card {{ background: #FFFEFC; border: 1px solid #E8E0D6; border-radius: 20px; padding: 1.2rem 1.35rem; box-shadow: 0 8px 26px rgba(48,37,31,.045); }}
        .swatch {{ min-height: 92px; border-radius: 14px; border: 1px solid rgba(48,37,31,.12); }}
        .muted, [data-testid="stCaptionContainer"] {{ color: var(--muted-ink); }}
        .stButton > button[kind="primary"] {{
            background: var(--ink);
            border-color: var(--ink);
            border-radius: 12px;
            color: #FFFFFF;
            min-height: 2.9rem;
        }}
        .stButton > button[kind="primary"] * {{ color: #FFFFFF !important; }}
        .stButton > button {{ border-radius: 12px; color: var(--ink); }}
        [data-testid="stMetric"] {{ background: #FFFEFC; border: 1px solid #E8E0D6; border-radius: 16px; padding: 1rem; color: var(--ink); }}
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {{ color: var(--ink); }}
        input, textarea, [data-baseweb="select"] > div {{
            background-color: #FFFEFC;
            color: var(--ink);
            border-color: #B9AA98;
        }}
        input::placeholder, textarea::placeholder {{ color: var(--muted-ink); opacity: 1; }}
        [data-testid="stAlert"] {{ border-radius: 14px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def decode_image(image_bytes: bytes) -> np.ndarray:
    try:
        opened = Image.open(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("This file is not a readable JPG, JPEG, or PNG image.") from error
    with opened:
        if opened.format not in {"JPEG", "PNG"}:
            raise ValueError("Please upload a JPG, JPEG, or PNG image.")
        width, height = opened.size
        if width < 80 or height < 80:
            raise ValueError("Choose an image that is at least 80 × 80 pixels.")
        if width * height > 20_000_000:
            raise ValueError("This image is over 20 megapixels. Please resize it before uploading.")
        image = ImageOps.exif_transpose(opened).convert("RGB")
    return np.asarray(image)


def show_home() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Personal color, thoughtfully explored</div>
          <h1>Find the colors<br>that feel like you.</h1>
          <p>ToneMatch turns a well-lit portrait into a considered starting point for your wardrobe—never a rulebook.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    one, two, three = st.columns(3)
    with one:
        st.markdown('<div class="card"><div class="eyebrow">01 · Analyze</div><h3>Your visible skin tone</h3><p class="muted">Face landmarks help sample the forehead and cheeks while steering clear of the eyes and lips.</p></div>', unsafe_allow_html=True)
    with two:
        st.markdown('<div class="card"><div class="eyebrow">02 · Explore</div><h3>Your color direction</h3><p class="muted">Review a tentative undertone and seasonal palette, and adjust the result to match your own experience.</p></div>', unsafe_allow_html=True)
    with three:
        st.markdown('<div class="card"><div class="eyebrow">03 · Wear</div><h3>Ideas for your wardrobe</h3><p class="muted">Browse outfit-friendly color suggestions, HEX swatches, and shades to try with care.</p></div>', unsafe_allow_html=True)
    st.write("")
    st.info("For a more consistent estimate, use a front-facing photo in soft natural light without strong filters.")
    if st.button("Start my analysis", type="primary"):
        st.session_state["page"] = "Analyze My Colors"
        st.rerun()


def show_analysis() -> None:
    st.title("Analyze my colors")
    st.write("Upload a portrait or take a photo. Your image is processed locally for this session and is not saved by ToneMatch.")
    uploaded = st.file_uploader("Choose a portrait", type=["jpg", "jpeg", "png"], max_upload_size=15)
    camera = st.camera_input("Or use your camera")
    source = camera if camera is not None else uploaded
    if source is None:
        st.markdown('<div class="card"><span class="eyebrow">Photo tips</span><p>Use a clear, front-facing photo with even light. Keep your face unobstructed and avoid filters, tinted glasses, and strong makeup if possible.</p></div>', unsafe_allow_html=True)
        return

    try:
        image_rgb = decode_image(source.getvalue())
    except ValueError as error:
        st.error(str(error))
        return

    digest = hashlib.sha256(source.getvalue()).hexdigest()
    if st.session_state.get("image_digest") != digest:
        st.session_state["image_digest"] = digest
        st.session_state.pop("faces", None)
        st.session_state.pop("result", None)

    st.image(image_rgb, caption="Selected portrait", use_container_width=True)
    if st.button("Detect face", type="primary"):
        try:
            st.session_state["faces"] = detect_faces(image_rgb)
            st.session_state.pop("result", None)
        except FaceDetectionError as error:
            st.error(str(error))
            st.session_state.pop("faces", None)
            return

    faces: list[FaceRegion] | None = st.session_state.get("faces")
    if faces:
        st.success(f"Detected {len(faces)} face{'s' if len(faces) != 1 else ''}.")
        if len(faces) > 1:
            st.caption("Choose the person whose visible skin tone you would like to analyze.")
        selected = st.selectbox(
            "Face to analyze",
            options=range(len(faces)),
            format_func=lambda index: f"Face {index + 1}",
            key=f"selected_face_{digest}",
        )
        st.image(draw_face_boxes(image_rgb, faces, selected), caption="Face detection preview", use_container_width=True)
        if st.button("Analyze selected face", type="primary"):
            try:
                skin = analyze_skin(image_rgb, faces[selected], len(faces))
                undertone, undertone_reason = estimate_undertone(skin.lab)
                season, season_reason = classify_season(skin.lab, undertone)
                st.session_state["result"] = {
                    "skin": skin,
                    "undertone": undertone,
                    "undertone_reason": undertone_reason,
                    "season": season,
                    "season_reason": season_reason,
                    "face_index": selected,
                }
                st.session_state["undertone_choice"] = undertone
            except SkinAnalysisError as error:
                st.error(str(error))

    result = st.session_state.get("result")
    if result:
        show_results(image_rgb, faces, result)


def show_results(image_rgb: np.ndarray, faces: list[FaceRegion], result: dict) -> None:
    skin = result["skin"]
    st.divider()
    st.subheader("Colors that may suit you")
    st.write(
        "After you analyze your photo, ToneMatch uses your estimated undertone and "
        "season to choose clothing colors to try. These are suggestions, not rules."
    )

    estimated = result["undertone"].title()
    options = ["Warm", "Neutral", "Cool"]
    selected_undertone = st.session_state.get(
        "undertone_choice", result["undertone"]
    ).title()
    default_index = options.index(selected_undertone)
    with st.expander("Fine-tune your color direction"):
        chosen = st.selectbox(
            "Approximate undertone",
            options,
            index=default_index,
            help="A photograph cannot reliably determine undertone. Adjust this based on your own experience.",
        )
        st.caption(
            f"Automatic estimate: {estimated}. {result['undertone_reason']} "
            "Lighting and camera processing can affect this estimate."
        )
    st.session_state["undertone_choice"] = chosen.lower()

    season, reason = classify_season(skin.lab, chosen.lower())
    st.markdown(
        f'<div class="card"><div class="eyebrow">Your suggested color direction</div>'
        f'<h3>{season}</h3><p>{reason}</p>'
        '<p class="muted">This is an approximate wardrobe suggestion, not a definitive season. '
        'Hair, eyes, contrast, personal preference, and in-person color draping are not assessed.</p></div>',
        unsafe_allow_html=True,
    )
    palette = get_palette(season)
    show_featured_colors(palette["recommended"][:6], season)
    show_garment_recommendations(palette["recommended"])
    with st.expander(f"Explore all {season} palette colors"):
        show_palette(palette, title=f"{season} palette")

    with st.expander("See skin-color estimate and photo quality details"):
        x, y, width, height = faces[result["face_index"]].bbox
        margin_x, margin_y = max(width // 5, 1), max(height // 5, 1)
        x0, y0 = max(x - margin_x, 0), max(y - margin_y, 0)
        x1 = min(x + width + margin_x, image_rgb.shape[1])
        y1 = min(y + height + margin_y, image_rgb.shape[0])
        st.image(
            image_rgb[y0:y1, x0:x1],
            caption="Selected face",
            use_container_width=True,
        )
        st.markdown(
            f'<div class="card"><div class="eyebrow">Reference skin color only</div>'
            f'<div style="display:flex;align-items:center;gap:14px;margin:12px 0">'
            f'<div style="width:58px;height:58px;border-radius:50%;background:{skin.hex_code};border:1px solid #ddd"></div>'
            f'<div><strong>{skin.hex_code}</strong><br>'
            '<span class="muted">Sampled to help estimate the clothing palette</span></div></div></div>',
            unsafe_allow_html=True,
        )
        a, b = st.columns(2)
        a.metric("CIELAB · L*", f"{skin.lab[0]:.1f}")
        b.metric("HSV · H°", f"{skin.hsv[0]:.0f}°")
        st.caption(
            f"Sampled {skin.pixel_count:,} pixels. LAB a*: {skin.lab[1]:.1f} · "
            f"b*: {skin.lab[2]:.1f} · HSV S: {skin.hsv[1]:.0f}% · V: {skin.hsv[2]:.0f}%."
        )
        if skin.quality_warnings:
            for warning in skin.quality_warnings:
                st.warning(warning)
        else:
            st.info(
                "No obvious lighting or resolution issue was detected; image conditions can still affect the estimate."
            )

    report = {
        "application": "ToneMatch",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "face_count": skin.face_count,
        "selected_face": result["face_index"] + 1,
        "skin_color": {
            "hex": skin.hex_code,
            "rgb": list(skin.rgb),
            "lab": [round(value, 2) for value in skin.lab],
            "hsv": [round(value, 2) for value in skin.hsv],
            "sampled_pixels": skin.pixel_count,
        },
        "image_based_undertone_estimate": result["undertone"],
        "user_selected_undertone": chosen.lower(),
        "tentative_season": season,
        "season_reason": reason,
        "quality_warnings": skin.quality_warnings,
        "limitations": "Approximate image-based estimate; lighting, camera processing, cosmetics, and other personal color characteristics affect results.",
        "palette": palette,
    }
    st.download_button(
        "Download analysis report (JSON)",
        data=json.dumps(report, indent=2),
        file_name="tonematch-analysis.json",
        mime="application/json",
    )


def show_featured_colors(colors: list[dict], season: str) -> None:
    st.markdown(f"#### Top colors to try · {season}")
    st.caption(
        "Start with these colors for clothing near your face, such as a shirt, "
        "T-shirt, scarf, or dress."
    )
    columns = st.columns(3)
    for index, color in enumerate(colors):
        with columns[index % len(columns)]:
            st.markdown(
                f'<div class="swatch" style="background:{color["hex"]}"></div>'
                f'<p style="margin:.55rem 0 .1rem"><strong>{color["name"]}</strong></p>'
                f'<p class="muted" style="font-size:.84rem;margin:0">'
                f'{", ".join(color["garments"])}</p>',
                unsafe_allow_html=True,
            )
            st.code(color["hex"], language=None)


def show_garment_recommendations(colors: list[dict]) -> None:
    garment_types = (
        ("Dresses", "Dress"),
        ("Shirts", "Shirt"),
        ("T-shirts", "T-shirt"),
        ("Trousers", "Trousers"),
        ("Jackets", "Jacket"),
    )
    for heading, garment in garment_types:
        suggestions = [color for color in colors if garment in color["garments"]][:3]
        if not suggestions:
            continue
        st.markdown(f"#### {heading}")
        columns = st.columns(len(suggestions))
        for column, color in zip(columns, suggestions):
            with column:
                st.markdown(
                    f'<div class="swatch" style="background:{color["hex"]}"></div>'
                    f'<p style="margin:.55rem 0 .1rem"><strong>{color["name"]}</strong></p>',
                    unsafe_allow_html=True,
                )
                st.code(color["hex"], language=None)


def show_palette(palette: dict, title: str) -> None:
    st.markdown(f"#### {title}")
    st.caption("Try these colors in natural light and compare them alongside your face; personal preference comes first.")
    colors = palette["recommended"]
    for start in range(0, len(colors), 4):
        cols = st.columns(4)
        for column, color in zip(cols, colors[start : start + 4]):
            with column:
                st.markdown(
                    f'<div class="swatch" style="background:{color["hex"]}"></div>'
                    f'<p style="margin:.55rem 0 .1rem"><strong>{color["name"]}</strong></p>'
                    f'<p class="muted" style="font-size:.84rem;margin:0">{", ".join(color["garments"])}</p>',
                    unsafe_allow_html=True,
                )
                st.code(color["hex"], language=None)
    with st.expander("Colors to try with care"):
        colors = palette["use_with_care"]
        cols = st.columns(min(len(colors), 4))
        for column, color in zip(cols, colors):
            with column:
                st.markdown(
                    f'<div class="swatch" style="background:{color["hex"]}"></div>'
                    f'<p><strong>{color["name"]}</strong></p>',
                    unsafe_allow_html=True,
                )
                st.code(color["hex"], language=None)


def show_all_palettes() -> None:
    st.title("Color palettes")
    st.write("Explore the four traditional seasonal families. These are inspiration palettes, not a test of identity.")
    for season in ["Spring", "Summer", "Autumn", "Winter"]:
        with st.expander(season, expanded=season == "Spring"):
            palette = get_palette(season)
            st.write(palette["description"])
            show_palette(palette, f"{season} palette")


def show_about() -> None:
    st.title("About ToneMatch")
    st.markdown(
        """
        <div class="card">
        <h3>A useful estimate, not a verdict</h3>
        <p>ToneMatch detects facial landmarks with MediaPipe and samples approximate forehead and cheek regions. OpenCV converts the representative color into LAB and HSV; clustering helps reduce the influence of a few unusual pixels. Lighting checks flag some common photo-quality problems.</p>
        <p>Undertone and seasonal direction are heuristics. A single skin-color measurement cannot reliably determine a person's season or account for hair, eyes, contrast, makeup, camera white balance, or individual taste. Treat the results as an invitation to experiment.</p>
        <h3>Privacy by design</h3>
        <p>Analysis runs locally in the Streamlit process. ToneMatch does not upload or persist the photo. The downloadable report contains derived measurements and palette suggestions, not the photograph.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("ToneMatch is an educational style tool and does not provide medical or dermatological advice.")


def main() -> None:
    apply_styles()
    with st.sidebar:
        st.markdown(f'<div class="eyebrow">✦ ToneMatch</div><h2 style="margin-top:.25rem">Color, made personal.</h2>', unsafe_allow_html=True)
        page = st.radio(
            "Navigate",
            ["Home", "Analyze My Colors", "Color Palettes", "About"],
            index=["Home", "Analyze My Colors", "Color Palettes", "About"].index(
                st.session_state.get("page", "Home")
            ),
            label_visibility="collapsed",
        )
        st.session_state["page"] = page
        st.markdown("---")
        st.caption("A thoughtful starting point for your wardrobe.")
    if page == "Home":
        show_home()
    elif page == "Analyze My Colors":
        show_analysis()
    elif page == "Color Palettes":
        show_all_palettes()
    else:
        show_about()


if __name__ == "__main__":
    main()
