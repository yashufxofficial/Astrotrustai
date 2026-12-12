import io
import os
import traceback
from contextlib import redirect_stdout
from typing import Any, Dict

import numpy as np
import pandas as pd


def _get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def answer_with_verifiable_python(question: str, df: pd.DataFrame) -> Dict[str, Any]:
    """
    Ask Gemini to write a read-only pandas calculation snippet, execute it locally,
    and return both the natural-language answer AND the exact Python code + output trail.
    """
    client = _get_gemini_client()
    if not client:
        q_lower = question.lower()
        matched = df[df["pl_name"].str.lower().apply(lambda x: x in q_lower)] if "pl_name" in df else pd.DataFrame()
        if not matched.empty:
            cols = [c for c in ["pl_name", "pl_rade", "pl_bmasse", "pl_orbper"] if c in matched.columns]
            summary = matched[cols].to_string(index=False)
            return {
                "answer": f"Matched local records for your query (set `GEMINI_API_KEY` for full LLM reasoning):\n\n```\n{summary}\n```",
                "code": "matched = df[df['pl_name'].str.lower().apply(lambda x: x in question.lower())]",
                "raw_output": summary,
            }
        return {
            "answer": "Set `GEMINI_API_KEY` in your environment or Render dashboard to enable live Gemini natural-language analysis.",
            "code": None,
            "raw_output": None,
        }

    schema = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns[:18])
    prompt = f"""You are AstroTrust AI, a scientific data analyst.
The user has a pandas DataFrame `df` with columns: {schema}
Sample planet names: {df['pl_name'].dropna().unique()[:8].tolist() if 'pl_name' in df else []}

User question: {question}

Write ONLY a short, safe Python snippet (no imports, no file I/O, no network calls) that computes the exact answer from `df` and prints the result using `print(...)`.
Wrap the code in ```python ... ```."""

    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    text = resp.text or ""
    code = ""
    if "```python" in text:
        code = text.split("```python", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        code = text.split("```", 1)[1].split("```", 1)[0].strip()

    raw_output = ""
    if code:
        blocked = ("import ", "open(", "exec(", "eval(", "__", "os.", "sys.", "subprocess")
        if any(b in code for b in blocked):
            raw_output = "Blocked unsafe operation in generated code."
        else:
            buf = io.StringIO()
            try:
                safe_globals = {"__builtins__": {"print": print, "len": len, "round": round, "min": min, "max": max, "sum": sum, "sorted": sorted}}
                safe_locals = {"df": df.copy(), "pd": pd, "np": np}
                with redirect_stdout(buf):
                    exec(code, safe_globals, safe_locals)
                raw_output = buf.getvalue().strip() or "(Code ran with no stdout)"
            except Exception:
                raw_output = traceback.format_exc(limit=2)

    explain_prompt = f"""Based strictly on the verified Python output below, answer the user's question concisely and note any limitations.
Question: {question}
Verified Python Output:
{raw_output}
"""
    final_resp = client.models.generate_content(model="gemini-2.5-flash", contents=explain_prompt)
    return {
        "answer": final_resp.text or raw_output,
        "code": code,
        "raw_output": raw_output,
    }


def explain_disagreement(planet_name: str, bounds_df: pd.DataFrame) -> str:
    client = _get_gemini_client()
    if not client:
        return "Set `GEMINI_API_KEY` to generate an AI astrophysical explanation of why these papers diverge."
    cols = [c for c in ["pl_name", "lower_bound", "upper_bound", "ref_label"] if c in bounds_df.columns]
    table_txt = bounds_df[cols].to_string(index=False)
    prompt = (
        f"For exoplanet {planet_name}, published measurements show non-overlapping uncertainty intervals:\n"
        f"{table_txt}\n\n"
        "In 3 concise bullet points, explain the most likely astrophysical or observational reasons for this disagreement "
        "(e.g., stellar radius priors, transit vs RV, contamination, updated Gaia parallaxes)."
    )
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
    return resp.text or ""


def analyze_astro_image(image_bytes: bytes, question: str) -> str:
    client = _get_gemini_client()
    if not client:
        return "Set `GEMINI_API_KEY` to enable Gemini Vision analysis on uploaded astronomical images."
    from PIL import Image
    img = Image.open(io.BytesIO(image_bytes))
    prompt = (
        "You are AstroTrust AI. Analyze this astronomical image or plot objectively.\n"
        "Return structured sections: 1) Image Type & Subject, 2) Key Visual Features, 3) Scientific Limitations (note that PNG/JPG lacks FITS/WCS calibration).\n"
        f"User question: {question or 'Describe what is shown in this astronomical image.'}"
    )
    resp = client.models.generate_content(model="gemini-2.5-flash", contents=[img, prompt])
    return resp.text or ""


def transcribe_voice_audio(audio_bytes: bytes) -> str:
    client = _get_gemini_client()
    if not client:
        return ""
    from google.genai import types
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            "Transcribe this spoken astronomy question verbatim. Return only the question text.",
            types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
        ],
    )
    return (resp.text or "").strip()
