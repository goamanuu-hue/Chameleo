# Chameleo — AI Skin Tone & Color Suggestor

Chameleo is a local Streamlit app that samples approximate visible skin color from a portrait and suggests clothing colors to explore. It is an educational style tool—not a definitive personal-color assessment.

## Features

- Upload JPG/JPEG/PNG photos or capture one with a supported webcam.
- Find up to five faces with MediaPipe Face Mesh and choose which one to analyze.
- Sample approximate forehead and cheek regions, excluding the eye and mouth areas.
- Estimate a representative color using broad pixel-quality filters, two-cluster K-means, and a median; view its HEX, RGB, LAB, and HSV values.
- Flag some common image-quality issues and explain the limits of image-based undertone and seasonal estimates.
- Get six highlighted clothing colors matched to the estimated seasonal palette, plus suggestions grouped into dresses, shirts, T-shirts, trousers, and jackets; adjust the warm/neutral/cool estimate, explore complete Spring/Summer/Autumn/Winter palettes, and download a JSON report.
- Run locally without paid APIs. Photos are processed in the local Streamlit process and are not saved by the app.

## Requirements

- Python 3.10 or newer with a MediaPipe wheel available for your operating system. MediaPipe 1.x uses the Face Landmarker task; on first use, ToneMatch downloads its public model from Google's MediaPipe model storage and caches it under `~/.cache/tonematch`. Set `TONEMATCH_FACE_MODEL` to use an existing local model instead.
- A webcam is optional. Webcam capture depends on browser permission and device support.

## Run locally

From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

If PowerShell blocks activation, run the environment's executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Using the app

1. Select **Analyze My Colors** in the sidebar.
2. Upload a front-facing portrait or use the camera.
3. Choose **Detect face**. If multiple faces are found, select one.
4. Choose **Analyze selected face**, then review the estimate and adjust the undertone if needed.
5. Browse the clothing suggestions, copy HEX values from the code blocks, and optionally download the JSON report.

Soft, even natural light and a clear, unfiltered image generally make color estimates more useful. Strong makeup, tinted glasses, shadows, highlights, camera white balance, and display calibration can all change the result.

## Project layout

```text
app.py                    Streamlit UI and report download
tonematch/
  face_detection.py       MediaPipe face landmarks and preview
  skin_analysis.py        Region sampling, quality checks, color conversion
  undertone.py            Approximate LAB undertone heuristic
  season.py               Tentative seasonal direction heuristic
  recommendations.py      Palette loading and validation
data/
  palettes.json           Clothing colors and HEX codes
tests/
  test_analysis.py        Focused analysis and palette tests
```

## Method and limitations

The MediaPipe face mesh/landmarker is used to establish a face-relative bounding box. ToneMatch samples fixed proportional regions near the center forehead and both cheeks; these are approximations, not a semantic skin segmentation model. Broad LAB/HSV checks filter some extreme pixels, then K-means isolates a dominant cluster and the median of that cluster represents the visible color. LAB and HSV are useful descriptions of the sampled image pixels, not direct measurements of natural skin.

Undertone is inferred from the relative LAB a*/b* axes. Seasonal grouping uses the estimated undertone and approximate lightness/chroma to select a palette. It does not evaluate hair, eyes, overall contrast, draping response, or personal preference; skin RGB alone cannot reliably establish a season. Results are intentionally described as a starting point.

The JSON report includes derived color measurements, selected face number, warnings, and palette suggestions. It does not include the image itself. The application does not persist uploaded photos or send them to an external analysis service.

## Tests

```powershell
python -m unittest discover -s tests -v
```
