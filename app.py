import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.ai_engine import (
    analyze_astro_image,
    answer_with_verifiable_python,
    explain_disagreement,
    transcribe_voice_audio,
)
from core.analysis import (
    analyze_kepler_lightcurve,
    classify_planet_and_esi,
    compute_uncertainty_bounds,
    detect_disagreement,
    run_data_validation,
)
from core.data_loader import load_gaia_matches, load_kepler_lightcurve, load_nasa_exoplanets
from core.live_tap import fetch_planet_from_nasa_tap
from core.report_pdf import build_verification_pdf

st.set_page_config(page_title="AstroTrust AI", page_icon="🔭", layout="wide")

st.markdown(
    """
    <style>
    .stButton > button, .stDownloadButton > button {
        background-color: #0F766E !important;
        color: #FFFFFF !important;
        border: 1px solid #0D9488 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #115E59 !important;
        color: #FFFFFF !important;
    }
    [data-testid="stFileUploader"] section button {
        background-color: #1E293B !important;
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_cached_datasets():
    nasa_df, nasa_meta = load_nasa_exoplanets()
    nasa_df = classify_planet_and_esi(nasa_df)
    gaia_df, gaia_meta = load_gaia_matches()
    kepler_df, kepler_meta = load_kepler_lightcurve()
    kepler_stats = analyze_kepler_lightcurve(kepler_df)
    return nasa_df, nasa_meta, gaia_df, gaia_meta, kepler_df, kepler_meta, kepler_stats


nasa_df, nasa_meta, gaia_df, gaia_meta, kepler_df, kepler_meta, kepler_stats = get_cached_datasets()

with st.sidebar:
    st.title("🔭 AstroTrust AI")
    st.caption("Reliability-aware astronomical data analysis")
    data_mode = st.radio(
        "Dataset Source",
        ["Local Cached Dataset (Fast)", "Live NASA TAP Query (Any Planet)"],
    )
    if data_mode == "Live NASA TAP Query (Any Planet)":
        live_query = st.text_input("Search NASA Exoplanet Archive", placeholder="e.g. TRAPPIST-1 e")
        if st.button("Fetch Live from NASA") and live_query.strip():
            with st.spinner("Querying NASA Exoplanet Archive TAP..."):
                try:
                    live_df = fetch_planet_from_nasa_tap(live_query.strip())
                    if live_df is not None and not live_df.empty:
                        st.session_state["live_df"] = classify_planet_and_esi(live_df)
                        st.success(f"Loaded {len(live_df)} live records!")
                    else:
                        st.warning("No matching records found on NASA TAP.")
                except Exception as exc:
                    st.error(f"NASA TAP error: {exc}")
    if "live_df" in st.session_state and st.button("Reset to Default Dataset"):
        del st.session_state["live_df"]

active_df = st.session_state.get("live_df", nasa_df)

st.title("🔭 AstroTrust AI")
st.markdown(
    "**LLM-Based Natural Language Interface for Intelligent Astronomical Data Analysis**  \n"
    "Reliability-aware exploration with scientific validation, uncertainty conflict detection, and traceable evidence."
)

tab_ask, tab_data, tab_compare, tab_kepler, tab_prov = st.tabs([
    "💬 Ask & Voice AI",
    "📊 Data & ESI Map",
    "⚖️ Uncertainty Comparison",
    "🌟 Kepler Transit & Gaia",
    "🔐 Provenance & PDF Report",
])

with tab_ask:
    st.subheader("Ask AstroTrust (Verifiable Python + Gemini)")
    st.caption("Gemini translates your question into Python code executed on the verified dataset—zero black-box guessing.")

    col_q, col_v = st.columns([2, 1])
    with col_v:
        st.markdown("**🎤 Voice Question**")
        try:
            from streamlit_mic_recorder import mic_recorder
            audio = mic_recorder(start_prompt="🎤 Start Recording", stop_prompt="⏹ Stop", key="astro_mic")
            if audio and audio.get("bytes"):
                with st.spinner("Transcribing voice..."):
                    transcript = transcribe_voice_audio(audio["bytes"])
                    if transcript:
                        st.session_state["voice_q"] = transcript
                        st.info(f"Heard: {transcript}")
        except Exception:
            st.caption("Install `streamlit-mic-recorder` for live browser mic capture.")

    with col_q:
        default_q = st.session_state.get("voice_q", "Compare the radius measurements of EPIC 201595106 b")
        user_q = st.text_input("Enter your astronomical question", value=default_q)
        if st.button("Analyse Question"):
            with st.spinner("Running verifiable analysis..."):
                res = answer_with_verifiable_python(user_q, active_df)
            st.markdown(res["answer"])
            if res.get("code"):
                with st.expander("🔍 View Executed Python Code & Raw Output (Zero-Hallucination Trail)"):
                    st.code(res["code"], language="python")
                    st.text(res["raw_output"])

    st.subheader("🖼️ Astronomical Image Analysis")
    img_file = st.file_uploader("Upload an astronomical image (JPG, PNG)", type=["jpg", "jpeg", "png"])
    img_q = st.text_input("Question about the uploaded image (optional)", placeholder="What structure or light-curve pattern is visible?")
    if img_file and st.button("Analyse Image"):
        st.image(img_file, width=320)
        with st.spinner("Analyzing image with Gemini Vision..."):
            st.markdown(analyze_astro_image(img_file.read(), img_q))

with tab_data:
    st.subheader("Dataset Overview & Integrity Validation")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", len(active_df))
    c2.metric("Unique planets", active_df["pl_name"].nunique() if "pl_name" in active_df else 0)
    c3.metric("Duplicate records", int(active_df.duplicated().sum()))
    c4.metric("Mass limit records", int((active_df.get("pl_masselim", 0) != 0).sum()) if "pl_masselim" in active_df else 0)

    display_cols = [c for c in ["pl_name", "hostname", "pl_rade", "pl_radestr_clean", "pl_bmasse", "pl_orbper", "planet_class", "esi_score", "ref_url"] if c in active_df.columns]
    with st.expander("View Cleaned NASA Dataset (HTML-stripped & Link-formatted)", expanded=True):
        st.dataframe(
            active_df[display_cols].fillna("—"),
            column_config={"ref_url": st.column_config.LinkColumn("Reference Link")},
            use_container_width=True,
        )

    st.subheader("Earth Similarity Index (ESI) & Planet Classification")
    plot_df = active_df.dropna(subset=[c for c in ["pl_rade", "pl_orbper"] if c in active_df.columns])
    if not plot_df.empty and "pl_orbper" in plot_df.columns:
        fig_esi = px.scatter(
            plot_df,
            x="pl_orbper",
            y="pl_rade",
            color="planet_class",
            size="esi_score" if "esi_score" in plot_df else None,
            hover_name="pl_name",
            log_x=True,
            log_y=True,
            labels={"pl_orbper": "Orbital Period (days, log)", "pl_rade": "Planet Radius (Earth Radii, log)"},
            title="Exoplanet Radius vs Orbital Period (Sized by ESI Score)",
        )
        st.plotly_chart(fig_esi, use_container_width=True)

    st.subheader("Data Validation Summary")
    st.dataframe(run_data_validation(active_df), use_container_width=True, hide_index=True)

with tab_compare:
    st.subheader("Published Measurement Comparison (Error-Bar Forest Plot)")
    planets = sorted(active_df["pl_name"].dropna().unique().tolist()) if "pl_name" in active_df else []
    param_choice = st.selectbox("Select Parameter", ["Planetary Radius (pl_rade)", "Planetary Mass (pl_bmasse)"])
    val_col, e1, e2 = ("pl_rade", "pl_radeerr1", "pl_radeerr2") if "Radius" in param_choice else ("pl_bmasse", "pl_bmasseerr1", "pl_bmasseerr2")

    col_a, col_b = st.columns(2)
    p1 = col_a.selectbox("First Exoplanet", planets, index=0 if planets else None)
    p2 = col_b.selectbox("Second Exoplanet", planets, index=min(1, len(planets) - 1) if planets else None)

    selected = [p for p in [p1, p2] if p]
    if selected:
        sub = active_df[active_df["pl_name"].isin(selected)]
        bounds = compute_uncertainty_bounds(sub, val_col, e1, e2)
        if not bounds.empty:
            bounds["label"] = bounds["pl_name"] + " | " + bounds.get("ref_label", pd.Series(["Ref"] * len(bounds)))
            fig_forest = go.Figure()
            for pname in selected:
                p_rows = bounds[bounds["pl_name"] == pname]
                if p_rows.empty:
                    continue
                fig_forest.add_trace(go.Scatter(
                    x=p_rows[val_col],
                    y=p_rows["label"],
                    mode="markers",
                    name=pname,
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=p_rows["err_up"],
                        arrayminus=p_rows["err_lo"],
                    ),
                    marker=dict(size=10),
                ))
            fig_forest.update_layout(
                title=f"{param_choice} — Published Measurements & Uncertainty Intervals",
                xaxis_title=val_col,
                height=max(320, 45 * len(bounds)),
            )
            st.plotly_chart(fig_forest, use_container_width=True)

            for pname in selected:
                p_bounds = bounds[bounds["pl_name"] == pname]
                disagree, msg = detect_disagreement(p_bounds)
                if disagree:
                    st.warning(f"**{pname}:** {msg}")
                    if st.button(f"Explain why {pname} papers disagree", key=f"exp_{pname}"):
                        st.info(explain_disagreement(pname, p_bounds))
                else:
                    st.success(f"**{pname}:** {msg}")

with tab_kepler:
    st.subheader("Kepler Brightness & Transit Dip Analysis")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total observations", kepler_stats["total_observations"])
    k2.metric("Quality-zero", kepler_stats["quality_zero"])
    k3.metric("Flagged", kepler_stats["flagged"])
    k4.metric("Best BLS Period (d)", kepler_stats["best_period_days"] or "N/A")

    time_col = "TIME" if "TIME" in kepler_df else kepler_df.columns[0]
    flux_col = "RELATIVE_FLUX_PPM" if "RELATIVE_FLUX_PPM" in kepler_df else kepler_df.columns[-1]
    fig_lc = px.scatter(
        kepler_df,
        x=time_col,
        y=flux_col,
        color=kepler_df["SAP_QUALITY"].eq(0).map({True: "Quality-zero", False: "Flagged"}) if "SAP_QUALITY" in kepler_df else None,
        title="Kepler Stellar Light Curve",
        labels={time_col: "Kepler Mission Time (days)", flux_col: "Relative Brightness (ppm)"},
    )
    st.plotly_chart(fig_lc, use_container_width=True)

    if kepler_stats["folded_df"] is not None:
        st.subheader(f"Phase-Folded Transit Curve (Detected Period: {kepler_stats['best_period_days']} days)")
        fig_fold = px.scatter(
            kepler_stats["folded_df"],
            x="phase",
            y="detrended_ppm",
            opacity=0.65,
            title="Detrended Phase-Folded Light Curve (Look for U-shaped Transit Dip at Phase 0)",
            labels={"phase": "Orbital Phase", "detrended_ppm": "Detrended Flux (ppm)"},
        )
        st.plotly_chart(fig_fold, use_container_width=True)

    st.subheader("Gaia DR3 Cross-Match Records")
    st.dataframe(gaia_df, use_container_width=True)

with tab_prov:
    st.subheader("Reproducibility, Provenance & 1-Click PDF Report")
    provenance_list = [nasa_meta, gaia_meta, kepler_meta]
    for meta in provenance_list:
        with st.expander(f"{meta['source']} — {meta['mode']} ({meta['record_count']} records)"):
            st.json(meta)

    pdf_bytes = build_verification_pdf(
        validation_df=run_data_validation(active_df),
        kepler_stats=kepler_stats,
        provenance_list=provenance_list,
        selected_planet=str(active_df["pl_name"].iloc[0]) if "pl_name" in active_df and not active_df.empty else "N/A",
    )
    col_d1, col_d2 = st.columns(2)
    col_d1.download_button(
        "📄 Download Full Verification Report (PDF)",
        data=pdf_bytes,
        file_name="astrotrust_verification_report.pdf",
        mime="application/pdf",
    )
    col_d2.download_button(
        "📥 Download Cleaned NASA Dataset (CSV)",
        data=active_df.to_csv(index=False).encode("utf-8"),
        file_name="astrotrust_cleaned_nasa.csv",
        mime="text/csv",
    )
