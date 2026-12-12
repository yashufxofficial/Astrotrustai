# AstroTrust AI (Upgraded Edition)

## What Was Fixed & Added
1. **Clean 5-Tab UI + Fixed Button Contrast**: Eliminated dark-on-dark unreadable buttons and split the long single-page layout into fast, cached tabs.
2. **HTML Table Cleanup**: Strips raw `&plusmn;` and `<a href=...>` HTML from NASA `pl_radestr` and `pl_refname` into clean clickable citations.
3. **Live NASA TAP Query**: Query any exoplanet live from NASA Exoplanet Archive (free, no API key).
4. **Error-Bar Forest Plot + AI Conflict Explainer**: Visually inspect overlapping/non-overlapping paper uncertainties.
5. **Kepler BLS Transit Finder + ESI Map**: `astropy.timeseries.BoxLeastSquares` phase-folded transit curve + Earth Similarity Index scatter plot.
6. **Zero-Hallucination Python Trail + 1-Click PDF Report**: Shows executed Python code behind AI answers and exports a PDF provenance brief.

## Run Locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_key_here"
streamlit run app.py
```

## Deploy on Render
1. Push this folder to GitHub.
2. Connect the repo on Render (it will auto-read `render.yaml`).
3. Add `GEMINI_API_KEY` in Render Environment Variables.
