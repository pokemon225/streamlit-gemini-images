# Gemini Image Generator (Streamlit)

Web UI for generating and editing images with Gemini image models.

## Features
- Prompt box
- Upload multiple input images (PNG, JPG, WEBP, BMP, GIF, SVG — SVGs are rasterized)
- Pick the model (built-in list, load the list from the API, or type a custom id)
- Aspect ratio and resolution tier (1K / 2K / 4K), or Auto
- Output size: same as a reference image, scaled %, custom W×H, or as generated
- Fit mode: contain / pad / stretch
- Generate several images at once, download them, and reuse a result as a new input
- Revise a result with follow-up prompts in a chat; each revision sends the whole
  conversation so far. When a turn makes several images, pick which one to revise.

## Setup
```powershell
cd streamlit_app
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

API key: put `GEMINI_API_KEY=...` in `streamlit_app/.env` or the project root `.env`.
The key is not shown in the app.

## Run
```powershell
..\.venv\Scripts\python.exe -m streamlit run app.py
```
