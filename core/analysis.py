from typing import Dict, Tuple
import numpy as np
import pandas as pd


def run_data_validation(df: pd.DataFrame) -> pd.DataFrame:
    """Run transparent scientific integrity checks on the exoplanet dataset."""
    checks = {
        "total_records": int(len(df)),
        "missing_planet_names": int(df["pl_name"].isna().sum()) if "pl_name" in df else 0,
        "duplicate_records": int(df.duplicated().sum()),
        "invalid_radius_uncertainties": int(
            ((df.get("pl_radeerr1", pd.Series(dtype=float)) < 0) |
             (df.get("pl_radeerr2", pd.Series(dtype=float)) > 0)).sum()
        ) if "pl_radeerr1" in df and "pl_radeerr2" in df else 0,
        "invalid_mass_uncertainties": int(
            ((df.get("pl_bmasseerr1", pd.Series(dtype=float)) < 0) |
             (df.get("pl_bmasseerr2", pd.Series(dtype=float)) > 0)).sum()
        ) if "pl_bmasseerr1" in df and "pl_bmasseerr2" in df else 0,
        "radius_limit_records": int((df.get("pl_radelim", 0) != 0).sum()) if "pl_radelim" in df else 0,
        "mass_limit_records": int((df.get("pl_masselim", 0) != 0).sum()) if "pl_masselim" in df else 0,
    }
    return pd.DataFrame([{"Validation Check": k, "Result": v} for k, v in checks.items()])


def compute_uncertainty_bounds(df: pd.DataFrame, val_col: str, err1_col: str, err2_col: str) -> pd.DataFrame:
    sub = df.dropna(subset=[val_col]).copy()
    err_up = pd.to_numeric(sub.get(err1_col, 0), errors="coerce").fillna(0).abs()
    err_lo = pd.to_numeric(sub.get(err2_col, 0), errors="coerce").fillna(0).abs()
    sub["err_up"] = err_up
    sub["err_lo"] = err_lo
    sub["lower_bound"] = sub[val_col] - err_lo
    sub["upper_bound"] = sub[val_col] + err_up
    return sub


def detect_disagreement(bounds_df: pd.DataFrame) -> Tuple[bool, str]:
    if len(bounds_df) < 2:
        return False, "Single measurement — no cross-paper comparison available."
    max_lower = bounds_df["lower_bound"].max()
    min_upper = bounds_df["upper_bound"].min()
    if max_lower > min_upper:
        return True, "Potential disagreement detected: some reported uncertainty intervals do not overlap."
    return False, "Consistent within uncertainties: reported intervals overlap."


def classify_planet_and_esi(df: pd.DataFrame) -> pd.DataFrame:
    """Compute an Earth Similarity Index (radius+period proxy) and planet size class."""
    out = df.copy()
    if "pl_rade" not in out.columns:
        return out
    r = pd.to_numeric(out["pl_rade"], errors="coerce")

    def _classify(rad):
        if pd.isna(rad):
            return "Unknown"
        if rad < 1.25:
            return "Earth-sized"
        if rad < 2.0:
            return "Super-Earth"
        if rad < 4.0:
            return "Sub-Neptune"
        if rad < 10.0:
            return "Neptune-like"
        return "Gas Giant"

    out["planet_class"] = r.apply(_classify)
    esi_r = np.where(r.notna() & (r > 0), (1.0 - np.abs(r - 1.0) / (r + 1.0)) ** 0.57, np.nan)
    if "pl_orbper" in out.columns:
        p = pd.to_numeric(out["pl_orbper"], errors="coerce")
        esi_p = np.where(p.notna() & (p > 0), (1.0 - np.abs(p - 365.25) / (p + 365.25)) ** 0.43, 0.5)
        out["esi_score"] = np.round(np.sqrt(esi_r * esi_p), 3)
    else:
        out["esi_score"] = np.round(esi_r, 3)
    return out


def analyze_kepler_lightcurve(df: pd.DataFrame) -> Dict:
    """Analyze quality flags and run Box Least Squares transit periodogram if astropy is available."""
    work = df.copy()
    time_col = "TIME" if "TIME" in work.columns else work.columns[0]
    flux_col = "RELATIVE_FLUX_PPM" if "RELATIVE_FLUX_PPM" in work.columns else work.columns[-1]
    qual_col = "SAP_QUALITY" if "SAP_QUALITY" in work.columns else None

    if qual_col:
        q0 = work[work[qual_col] == 0].dropna(subset=[time_col, flux_col])
        flagged_count = int((work[qual_col] != 0).sum())
    else:
        q0 = work.dropna(subset=[time_col, flux_col])
        flagged_count = 0

    stats = {
        "total_observations": int(len(work)),
        "quality_zero": int(len(q0)),
        "flagged": flagged_count,
        "min_ppm": float(q0[flux_col].min()) if len(q0) else 0.0,
        "max_ppm": float(q0[flux_col].max()) if len(q0) else 0.0,
        "mean_ppm": float(q0[flux_col].mean()) if len(q0) else 0.0,
        "best_period_days": None,
        "folded_df": None,
    }

    if len(q0) >= 50:
        try:
            from astropy.timeseries import BoxLeastSquares
            t = q0[time_col].to_numpy(dtype=float)
            y = q0[flux_col].to_numpy(dtype=float)
            smooth = pd.Series(y).rolling(window=max(15, len(y) // 40), center=True, min_periods=1).median().to_numpy()
            y_detrend = y - smooth
            periods = np.linspace(0.5, min(10.0, (t.max() - t.min()) / 2.5), 1500)
            bls = BoxLeastSquares(t, y_detrend)
            power = bls.power(periods, 0.08)
            best_idx = int(np.argmax(power.power))
            best_p = float(power.period[best_idx])
            t0 = float(power.transit_time[best_idx])
            phase = ((t - t0 + 0.5 * best_p) % best_p) / best_p - 0.5
            folded = pd.DataFrame({"phase": phase, "detrended_ppm": y_detrend}).sort_values("phase")
            stats["best_period_days"] = round(best_p, 4)
            stats["folded_df"] = folded
        except Exception:
            pass
    return stats
