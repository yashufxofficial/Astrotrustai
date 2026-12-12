import hashlib
import html
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def clean_html_text(val: object) -> str:
    """Strip raw HTML tags and decode entities like &plusmn; from NASA TAP strings."""
    if pd.isna(val) or str(val).strip() in ("", "None", "nan", "NaN"):
        return "—"
    text = html.unescape(str(val))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or "—"


def extract_ref_label_and_url(ref_val: object) -> Tuple[str, Optional[str]]:
    """Extract clean citation label and ADS/ExoFOP URL from NASA pl_refname HTML anchor."""
    if pd.isna(ref_val) or str(ref_val).strip() in ("", "None", "nan"):
        return "Unknown reference", None
    raw = str(ref_val)
    href_match = re.search(r'href=["\']?([^"\'\s>]+)', raw)
    url = href_match.group(1) if href_match else None
    text = re.sub(r"<[^>]+>", "", raw).strip()
    if not text:
        refstr_match = re.search(r'refstr=([^\s>]+)', raw)
        text = refstr_match.group(1).replace("__", " ").replace("_", " ").title() if refstr_match else "Reference"
    return text, url


def file_sha256(path: Path) -> str:
    if not path.exists():
        return "builtin-sample"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_fallback_exoplanets() -> pd.DataFrame:
    rows = [
        {"pl_name": "EPIC 201595106 b", "hostname": "EPIC 201595106", "ra": 174.12, "dec": 1.85,
         "pl_rade": 1.30, "pl_radeerr1": 0.10, "pl_radeerr2": -0.10, "pl_radelim": 0,
         "pl_radestr": "1.30±0.10", "pl_bmasse": 2.8, "pl_bmasseerr1": 0.6, "pl_bmasseerr2": -0.6,
         "pl_masselim": 0, "pl_orbper": 0.877,
         "pl_refname": "<a href=https://ui.adsabs.harvard.edu/abs/2021PSJ>Adams et al. 2021</a>"},
        {"pl_name": "EPIC 201595106 b", "hostname": "EPIC 201595106", "ra": 174.12, "dec": 1.85,
         "pl_rade": 1.565, "pl_radeerr1": 0.08, "pl_radeerr2": -0.079, "pl_radelim": 0,
         "pl_radestr": "1.565±0.08", "pl_bmasse": 3.1, "pl_bmasseerr1": 0.5, "pl_bmasseerr2": -0.5,
         "pl_masselim": 0, "pl_orbper": 0.877,
         "pl_refname": "<a href=https://ui.adsabs.harvard.edu/abs/2024AJ>Livingston et al. 2024</a>"},
        {"pl_name": "EPIC 201595106 b", "hostname": "EPIC 201595106", "ra": 174.12, "dec": 1.85,
         "pl_rade": 1.20, "pl_radeerr1": 0.09, "pl_radeerr2": -0.10, "pl_radelim": 0,
         "pl_radestr": "1.20±0.10", "pl_bmasse": None, "pl_bmasseerr1": None, "pl_bmasseerr2": None,
         "pl_masselim": 0, "pl_orbper": 0.877,
         "pl_refname": "<a href=https://ui.adsabs.harvard.edu/abs/2018AJ>Livingston et al. 2018</a>"},
        {"pl_name": "HATS-36 b", "hostname": "HATS-36", "ra": 291.45, "dec": -23.12,
         "pl_rade": 13.40, "pl_radeerr1": 1.10, "pl_radeerr2": -1.10, "pl_radelim": 0,
         "pl_radestr": "13.40±1.10", "pl_bmasse": 1020.0, "pl_bmasseerr1": 90.0, "pl_bmasseerr2": -90.0,
         "pl_masselim": 0, "pl_orbper": 4.175,
         "pl_refname": "<a href=https://ui.adsabs.harvard.edu/abs/2018AJ>Petigura et al. 2018</a>"},
        {"pl_name": "HATS-36 b", "hostname": "HATS-36", "ra": 291.45, "dec": -23.12,
         "pl_rade": 13.843, "pl_radeerr1": 0.48, "pl_radeerr2": -0.48, "pl_radelim": 0,
         "pl_radestr": "13.84±0.48", "pl_bmasse": 1040.0, "pl_bmasseerr1": 80.0, "pl_bmasseerr2": -80.0,
         "pl_masselim": 0, "pl_orbper": 4.175,
         "pl_refname": "<a href=https://ui.adsabs.harvard.edu/abs/2018AJ>Bayliss et al. 2018</a>"},
        {"pl_name": "Kepler-148 b", "hostname": "Kepler-148", "ra": 289.786, "dec": 46.858,
         "pl_rade": 1.65, "pl_radeerr1": 0.14, "pl_radeerr2": -0.14, "pl_radelim": 0,
         "pl_radestr": "1.65±0.14", "pl_bmasse": 3.4, "pl_bmasseerr1": 0.9, "pl_bmasseerr2": -0.9,
         "pl_masselim": 0, "pl_orbper": 1.729,
         "pl_refname": "<a href=https://ui.adsabs.harvard.edu/abs/2014ApJ>Rowe et al. 2014</a>"},
        {"pl_name": "Kepler-6 b", "hostname": "Kepler-6", "ra": 296.837, "dec": 48.240,
         "pl_rade": 13.316, "pl_radeerr1": 0.66, "pl_radeerr2": -0.66, "pl_radelim": 0,
         "pl_radestr": "13.32±0.66", "pl_bmasse": 212.0, "pl_bmasseerr1": 15.0, "pl_bmasseerr2": -15.0,
         "pl_masselim": 0, "pl_orbper": 3.234,
         "pl_refname": "<a href=https://ui.adsabs.harvard.edu/abs/2010ApJ>Dunham et al. 2010</a>"},
        {"pl_name": "TRAPPIST-1 e", "hostname": "TRAPPIST-1", "ra": 346.622, "dec": -5.041,
         "pl_rade": 0.920, "pl_radeerr1": 0.013, "pl_radeerr2": -0.012, "pl_radelim": 0,
         "pl_radestr": "0.920±0.013", "pl_bmasse": 0.692, "pl_bmasseerr1": 0.022, "pl_bmasseerr2": -0.022,
         "pl_masselim": 0, "pl_orbper": 6.101,
         "pl_refname": "<a href=https://ui.adsabs.harvard.edu/abs/2021PSJ>Agol et al. 2021</a>"},
    ]
    return pd.DataFrame(rows)


def clean_exoplanet_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns, strip raw HTML from pl_radestr & pl_refname, and extract citation URLs."""
    out = df.copy()
    if "pl_radestr" in out.columns:
        out["pl_radestr_clean"] = out["pl_radestr"].apply(clean_html_text)
    if "pl_bmassestr" in out.columns:
        out["pl_bmassestr_clean"] = out["pl_bmassestr"].apply(clean_html_text)
    if "pl_refname" in out.columns:
        parsed = out["pl_refname"].apply(extract_ref_label_and_url)
        out["ref_label"] = parsed.apply(lambda x: x[0])
        out["ref_url"] = parsed.apply(lambda x: x[1])
    return out


def load_nasa_exoplanets() -> Tuple[pd.DataFrame, Dict]:
    csv_path = DATA_DIR / "nasa_exoplanets.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        source_mode = "Local CSV"
    else:
        df = _build_fallback_exoplanets()
        source_mode = "Built-in Sample (drop your CSV in data/nasa_exoplanets.csv)"
    df = clean_exoplanet_dataframe(df)
    meta = {
        "source": "NASA Exoplanet Archive",
        "mode": source_mode,
        "file": str(csv_path.name) if csv_path.exists() else "builtin_sample",
        "sha256": file_sha256(csv_path),
        "record_count": int(len(df)),
        "columns": list(df.columns),
    }
    return df, meta


def load_gaia_matches() -> Tuple[pd.DataFrame, Dict]:
    csv_path = DATA_DIR / "gaia_matches.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        source_mode = "Local CSV"
    else:
        df = pd.DataFrame([
            {"source_id": 2130460394803778816, "ra": 287.9061, "dec": 46.9377, "parallax": 1.2914,
             "parallax_error": 0.0209, "pmra": 0.7065, "pmdec": -0.9896, "phot_g_mean_mag": 15.0476,
             "bp_rp": 1.0541, "separation_arcsec": 0.0005, "nasa_hostname": "Kepler-222"},
            {"source_id": 2127828988601389440, "ra": 289.7862, "dec": 46.8588, "parallax": 1.2413,
             "parallax_error": 0.0199, "pmra": -2.8774, "pmdec": 0.2937, "phot_g_mean_mag": 15.3230,
             "bp_rp": 1.1313, "separation_arcsec": 0.0012, "nasa_hostname": "Kepler-148"},
        ])
        source_mode = "Built-in Sample"
    meta = {
        "source": "Gaia DR3",
        "mode": source_mode,
        "sha256": file_sha256(csv_path),
        "record_count": int(len(df)),
    }
    return df, meta


def load_kepler_lightcurve() -> Tuple[pd.DataFrame, Dict]:
    kepler_dir = DATA_DIR / "kepler"
    candidates = sorted(kepler_dir.glob("*.csv")) if kepler_dir.exists() else []
    if candidates:
        path = candidates[0]
        df = pd.read_csv(path)
        source_mode = f"Local CSV ({path.name})"
        sha = file_sha256(path)
    else:
        rng = np.random.default_rng(42)
        time = np.linspace(130.0, 165.0, 1624)
        stellar_var = 2800.0 * np.sin(2 * np.pi * (time - 130.0) / 14.5)
        period = 1.729
        phase = ((time - 130.5) % period) / period
        in_transit = (phase < 0.03) | (phase > 0.97)
        transit = np.where(in_transit, -2200.0, 0.0)
        noise = rng.normal(0, 420.0, size=len(time))
        quality = np.where(rng.random(len(time)) < 0.134, 16, 0)
        rel_ppm = stellar_var + transit + noise
        df = pd.DataFrame({
            "TIME": time,
            "SAP_QUALITY": quality,
            "RELATIVE_FLUX_PPM": rel_ppm,
            "PDCSAP_FLUX": 11220.465 * (1.0 + rel_ppm / 1e6),
        })
        source_mode = "Built-in Sample Light Curve (Kepler-148 demo)"
        sha = "builtin-sample"
    meta = {
        "source": "Kepler",
        "mode": source_mode,
        "sha256": sha,
        "record_count": int(len(df)),
    }
    return df, meta
