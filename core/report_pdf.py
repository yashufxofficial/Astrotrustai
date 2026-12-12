from datetime import datetime, timezone
from typing import Dict
import pandas as pd
from fpdf import FPDF


def _ascii_safe(text: str) -> str:
    return str(text).encode("latin-1", "replace").decode("latin-1")


def build_verification_pdf(
    validation_df: pd.DataFrame,
    kepler_stats: Dict,
    provenance_list: list,
    selected_planet: str = "N/A",
    disagreement_msg: str = "",
) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "AstroTrust AI - Verification & Provenance Report", ln=True)

    pdf.set_font("Helvetica", "", 10)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.cell(0, 6, _ascii_safe(f"Generated: {ts} | Target Focus: {selected_planet}"), ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "1. Dataset Validation Checks", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for _, row in validation_df.iterrows():
        pdf.cell(0, 6, _ascii_safe(f"- {row['Validation Check']}: {row['Result']}"), ln=True)
    pdf.ln(3)

    if disagreement_msg:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "2. Measurement Consistency Check", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, _ascii_safe(disagreement_msg))
        pdf.ln(3)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "3. Kepler Light-Curve Summary", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _ascii_safe(
        f"Total: {kepler_stats.get('total_observations')} | Quality-zero: {kepler_stats.get('quality_zero')} | "
        f"Flagged: {kepler_stats.get('flagged')} | Best BLS Period (days): {kepler_stats.get('best_period_days') or 'N/A'}"
    ), ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, "4. Provenance & SHA-256 Fingerprints", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for meta in provenance_list:
        pdf.multi_cell(0, 5, _ascii_safe(
            f"{meta.get('source')} ({meta.get('mode')}) | Records: {meta.get('record_count')} | SHA-256: {meta.get('sha256')}"
        ))

    return bytes(pdf.output())
