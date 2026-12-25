import io
import os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

try:
    API_BASE_URL = st.secrets["API_BASE_URL"]
except Exception:
    API_BASE_URL = os.getenv("API_BASE_URL","http://127.0.0.1:8000")
OUTPUT_DIR = Path("outputs")

st.set_page_config(
    page_title="RoadGuard AI — Road Accident Risk Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
        .metric-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 12px;
        }
        .risk-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def call_predict(payload: dict) -> dict | None:
    try:
        res = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=60)
        res.raise_for_status()
        return res.json()
    except Exception as exc:
        st.error(f"Could not connect to FastAPI backend at {API_BASE_URL}: {exc}")
        return None


def risk_color(level: str) -> str:
    return {
        "Low": "#16a34a",
        "Moderate": "#d97706",
        "High": "#ea580c",
        "Critical": "#dc2626",
    }.get(level, "#334155")


def plot_shap_bar(top_factors: list[dict]):
    labels = [f"{f['feature']} = {f['value']}" for f in top_factors][::-1]
    impacts = [f["impact"] for f in top_factors][::-1]
    colors = ["#dc2626" if v > 0 else "#2563eb" for v in impacts]

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.barh(labels, impacts, color=colors, edgecolor="none", height=0.55)
    ax.axvline(0, color="#64748b", linewidth=0.9)
    ax.set_xlabel("SHAP Impact on Accident Risk (Red = Increases, Blue = Reduces)")
    ax.set_title("Top Feature Drivers (Local SHAP)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_model_comparison(breakdown: dict):
    models = ["CatBoost (45%)", "LightGBM (35%)", "XGBoost (20%)"]
    scores = [
        breakdown.get("catboost", 0),
        breakdown.get("lightgbm", 0),
        breakdown.get("xgboost", 0),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    bars = ax.bar(models, scores, color=["#0f766e", "#2563eb", "#7c3aed"], width=0.5)
    ax.set_ylim(0, max(1.0, max(scores) + 0.15))
    ax.set_ylabel("Predicted Risk Score")
    ax.set_title("Individual Model Predictions")
    for bar, s in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            s + 0.02,
            f"{s:.3f}",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# --- Sidebar: Live Weather Auto-Fill ---
with st.sidebar:
    st.title("RoadGuard AI")
    st.caption("Ensemble ML + SHAP Explainability + Live Weather")
    st.divider()

    st.subheader("Live Weather Auto-Fill")
    city_input = st.text_input("City name (Open-Meteo, free)", value="Kanpur")
    if st.button("Fetch Live Weather", use_container_width=True):
        try:
            w_res = requests.get(f"{API_BASE_URL}/weather/{city_input}", timeout=10)
            if w_res.status_code == 200:
                w_data = w_res.json()
                st.session_state["weather_info"] = w_data
                st.session_state["prefill_weather"] = w_data.get("weather", "clear")
                st.session_state["prefill_lighting"] = w_data.get("lighting", "daylight")
                st.success(
                    f"{w_data['city']}: {w_data['temperature_c']}°C, "
                    f"{w_data['weather']}, {w_data['lighting']}"
                )
            else:
                st.warning(f"City '{city_input}' not found.")
        except Exception as e:
            st.error(f"Weather fetch failed: {e}")

    st.divider()
    try:
        health = requests.get(f"{API_BASE_URL}/", timeout=3)
        if health.status_code == 200:
            st.success("FastAPI Backend: Connected")
        else:
            st.warning("FastAPI Backend: Unexpected status")
    except Exception:
        st.error("FastAPI Backend: Offline (start uvicorn)")

    st.caption("Built on 5-Fold CatBoost + LightGBM + XGBoost Ensemble")


# --- Header ---
st.title("RoadGuard AI: Road Accident Risk Analysis")
st.write(
    "Real-time accident risk scoring powered by an ensemble of gradient boosting models, "
    "SHAP local explainability, live weather data, and AI-generated safety recommendations."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Live Risk Predictor",
        "What-If Simulator",
        "Batch Hotspot Scanner",
        "Architecture & Research",
    ]
)

# ==========================================================
# TAB 1: LIVE RISK PREDICTOR + SHAP + AI ADVISORY
# ==========================================================
with tab1:
    st.subheader("Road & Environmental Parameters")

    c1, c2, c3 = st.columns(3)
    with c1:
        road_type = st.selectbox("Road Type", ["highway", "urban", "rural"])
        num_lanes = st.slider("Number of Lanes", 1, 8, 2)
        curvature = st.slider("Road Curvature (0 = straight, 1 = sharp)", 0.0, 1.0, 0.35, 0.05)
        speed_limit = st.slider("Speed Limit (km/h)", 20, 140, 60, 5)
    with c2:
        weather_options = ["clear", "rainy", "foggy"]
        default_w = st.session_state.get("prefill_weather", "clear")
        weather = st.selectbox(
            "Weather",
            weather_options,
            index=weather_options.index(default_w) if default_w in weather_options else 0,
        )
        lighting_options = ["daylight", "dim", "night"]
        default_l = st.session_state.get("prefill_lighting", "daylight")
        lighting = st.selectbox(
            "Lighting",
            lighting_options,
            index=lighting_options.index(default_l) if default_l in lighting_options else 0,
        )
        time_of_day = st.selectbox("Time of Day", ["morning", "afternoon", "evening", "night"])
        num_reported_accidents = st.number_input("Prior Reported Accidents", 0, 50, 1)
    with c3:
        road_signs_present = st.checkbox("Road Signs Present", value=True)
        public_road = st.checkbox("Public Road", value=True)
        holiday = st.checkbox("Holiday / Peak Travel Day", value=False)
        school_season = st.checkbox("School Season Active", value=False)

    payload = {
        "road_type": road_type,
        "num_lanes": int(num_lanes),
        "curvature": float(curvature),
        "speed_limit": int(speed_limit),
        "lighting": lighting,
        "weather": weather,
        "road_signs_present": road_signs_present,
        "public_road": public_road,
        "time_of_day": time_of_day,
        "holiday": holiday,
        "school_season": school_season,
        "num_reported_accidents": int(num_reported_accidents),
    }

    if st.button("Predict Accident Risk & Explain", type="primary", use_container_width=True):
        with st.spinner("Running ensemble models and SHAP explainer..."):
            result = call_predict(payload)
            if result:
                st.session_state["last_result"] = result
                st.session_state["last_payload"] = payload

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        color = risk_color(res["risk_level"])

        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ensemble Risk Score", f"{res['risk_score']:.4f}")
        m2.metric("Risk Level", res["risk_level"])
        m3.metric("Dataset Base Risk", f"{res['base_risk']:.4f}")
        m4.metric("Active Top Driver", res["top_factors"][0]["feature"] if res["top_factors"] else "-")

        st.progress(min(max(res["risk_score"], 0.0), 1.0))
        st.markdown(
            f"<span class='risk-badge' style='background:{color}20; color:{color};'>"
            f"Risk Assessment: {res['risk_level']} ({res['risk_score']*100:.1f}% risk index)</span>",
            unsafe_allow_html=True,
        )

        st.write("")
        ch1, ch2 = st.columns(2)
        with ch1:
            st.pyplot(plot_shap_bar(res["top_factors"]))
        with ch2:
            st.pyplot(plot_model_comparison(res["model_breakdown"]))

        st.subheader("AI Safety Advisory (Gemini)")
        if st.button("Generate Plain-English Safety Plan"):
            with st.spinner("Generating recommendations from SHAP drivers..."):
                try:
                    adv_res = requests.post(
                        f"{API_BASE_URL}/ai-advisory",
                        json={
                            "risk_score": res["risk_score"],
                            "risk_level": res["risk_level"],
                            "top_factors": res["top_factors"],
                            "city": st.session_state.get("weather_info", {}).get("city"),
                        },
                        timeout=25,
                    )
                    if adv_res.status_code == 200:
                        st.info(adv_res.json().get("advisory", "No advisory returned."))
                    else:
                        st.warning(f"Advisory error: {adv_res.text}")
                except Exception as exc:
                    st.error(f"Could not generate advisory: {exc}")


# ==========================================================
# TAB 2: WHAT-IF RISK SIMULATOR
# ==========================================================
with tab2:
    st.subheader("What-If Safety Intervention Simulator")
    st.write(
        "Test how engineering or policy changes (like lowering speed limits, improving lighting, "
        "or adding signage) reduce predicted accident risk compared to your baseline road."
    )

    base = st.session_state.get(
        "last_payload",
        {
            "road_type": "highway",
            "num_lanes": 2,
            "curvature": 0.6,
            "speed_limit": 90,
            "lighting": "night",
            "weather": "rainy",
            "road_signs_present": False,
            "public_road": True,
            "time_of_day": "night",
            "holiday": False,
            "school_season": False,
            "num_reported_accidents": 2,
        },
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_speed = st.slider("Proposed Speed Limit (km/h)", 20, 140, max(20, base["speed_limit"] - 20), 5)
    with s2:
        sim_lighting = st.selectbox("Proposed Lighting", ["daylight", "dim", "night"], index=0)
    with s3:
        sim_signs = st.checkbox("Add/Maintain Road Signs", value=True)

    if st.button("Compare Baseline vs. Intervention", type="primary"):
        sim_payload = dict(base)
        sim_payload["speed_limit"] = int(sim_speed)
        sim_payload["lighting"] = sim_lighting
        sim_payload["road_signs_present"] = sim_signs

        base_res = call_predict(base)
        sim_res = call_predict(sim_payload)

        if base_res and sim_res:
            diff = sim_res["risk_score"] - base_res["risk_score"]
            pct = (diff / base_res["risk_score"] * 100) if base_res["risk_score"] > 0 else 0

            b1, b2, b3 = st.columns(3)
            b1.metric("Baseline Risk", f"{base_res['risk_score']:.4f}", base_res["risk_level"])
            b2.metric(
                "After Intervention",
                f"{sim_res['risk_score']:.4f}",
                f"{diff:+.4f} ({pct:+.1f}%)",
                delta_color="inverse",
            )
            b3.metric(
                "Risk Reduction",
                f"{max(0.0, -pct):.1f}%" if diff < 0 else "0.0%",
            )

            fig, ax = plt.subplots(figsize=(5.5, 2.8))
            ax.bar(
                ["Baseline", "After Intervention"],
                [base_res["risk_score"], sim_res["risk_score"]],
                color=["#dc2626", "#16a34a"],
                width=0.45,
            )
            ax.set_ylabel("Predicted Risk Score")
            ax.set_title("Impact of Safety Intervention")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)


# ==========================================================
# TAB 3: BATCH HOTSPOT SCANNER (CSV)
# ==========================================================
with tab3:
    st.subheader("Batch CSV Hotspot Scanner")
    st.write(
        "Upload a CSV containing road segments to score multiple locations at once "
        "and flag high-risk accident hotspots (score ≥ 0.65)."
    )

    uploaded = st.file_uploader("Upload road segments CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(batch_df)}** rows.")
        st.dataframe(batch_df.head(5), use_container_width=True)

        if st.button("Score Top 50 Rows via API"):
            scored_rows = []
            progress = st.progress(0)
            limit = min(50, len(batch_df))
            for i in range(limit):
                row = batch_df.iloc[i].to_dict()
                row_payload = {
                    "road_type": str(row.get("road_type", "highway")),
                    "num_lanes": int(row.get("num_lanes", 2)),
                    "curvature": float(row.get("curvature", 0.3)),
                    "speed_limit": int(row.get("speed_limit", 60)),
                    "lighting": str(row.get("lighting", "daylight")),
                    "weather": str(row.get("weather", "clear")),
                    "road_signs_present": bool(row.get("road_signs_present", True)),
                    "public_road": bool(row.get("public_road", True)),
                    "time_of_day": str(row.get("time_of_day", "afternoon")),
                    "holiday": bool(row.get("holiday", False)),
                    "school_season": bool(row.get("school_season", False)),
                    "num_reported_accidents": int(row.get("num_reported_accidents", 0)),
                }
                pred = call_predict(row_payload)
                if pred:
                    scored_rows.append(
                        {
                            **row_payload,
                            "predicted_risk": pred["risk_score"],
                            "risk_level": pred["risk_level"],
                        }
                    )
                progress.progress((i + 1) / limit)

            if scored_rows:
                out_df = pd.DataFrame(scored_rows).sort_values("predicted_risk", ascending=False)
                hotspots = out_df[out_df["predicted_risk"] >= 0.65]
                st.success(f"Scored {len(out_df)} segments. Found {len(hotspots)} high-risk hotspots (≥ 0.65).")
                st.dataframe(out_df, use_container_width=True)

                buf = io.StringIO()
                out_df.to_csv(buf, index=False)
                st.download_button(
                    "Download Scored Report (CSV)",
                    data=buf.getvalue(),
                    file_name="roadguard_hotspot_report.csv",
                    mime="text/csv",
                )


# ==========================================================
# TAB 4: ARCHITECTURE FLOWCHART & RESEARCH BENCHMARKS
# ==========================================================
with tab4:
    st.subheader("End-to-End System Architecture Flowchart")
    st.graphviz_chart(
        """
        digraph RoadGuard {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#cbd5e1", fillcolor="#f8fafc"];

            UI [label="Streamlit Dashboard\\n(Inputs • What-If • Batch CSV)", fillcolor="#dbeafe", color="#2563eb"];
            API [label="FastAPI Backend\\n(/predict • /weather • /ai-advisory)", fillcolor="#dcfce7", color="#16a34a"];
            PREP [label="Leakage-Free Preprocessor\\n(Domain FE • Median Impute)", fillcolor="#fef9c3", color="#ca8a04"];
            ENS [label="Weighted Ensemble\\n45% CatBoost + 35% LightGBM\\n+ 20% XGBoost", fillcolor="#ede9fe", color="#7c3aed"];
            SHAP [label="SHAP TreeExplainer\\n(Local & Global Impacts)", fillcolor="#fee2e2", color="#dc2626"];
            EXT [label="Free External APIs\\nOpen-Meteo Weather\\nGemini Safety Advisor", fillcolor="#f1f5f9", color="#475569"];

            UI -> API [label="JSON"];
            API -> PREP;
            PREP -> ENS;
            PREP -> SHAP;
            ENS -> API [label="Risk Score"];
            SHAP -> API [label="Top Drivers"];
            API -> EXT [dir=both];
            API -> UI [label="Score + Chart + Tips"];
        }
        """
    )

    st.divider()
    st.subheader("Model Benchmark: Research Paper vs. RoadGuard AI (5-Fold CV)")
    bench_df = pd.DataFrame(
        [
            {"Model": "Paper Baseline — Random Forest", "RMSE": 0.06270, "R²": 0.85770},
            {"Model": "Paper Baseline — ANN", "RMSE": 0.05670, "R²": 0.88350},
            {"Model": "Paper Baseline — LightGBM", "RMSE": 0.05630, "R²": 0.88510},
            {"Model": "Paper Baseline — CatBoost", "RMSE": 0.05630, "R²": 0.88540},
            {"Model": "RoadGuard AI — LightGBM (5-Fold)", "RMSE": 0.05613, "R²": 0.88625},
            {"Model": "RoadGuard AI — CatBoost (5-Fold)", "RMSE": 0.05611, "R²": 0.88634},
            {"Model": "RoadGuard AI — XGBoost (5-Fold)", "RMSE": 0.05610, "R²": 0.88636},
            {"Model": "RoadGuard AI — Weighted Ensemble", "RMSE": 0.05607, "R²": 0.88647},
        ]
    )
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    st.subheader("Saved Analysis & Explainability Plots")
    p1, p2, p3 = st.columns(3)
    for col, fname, caption in [
        (p1, "eda_target_dist.png", "Target Risk Distribution"),
        (p2, "eda_correlation.png", "Numeric Feature Correlation"),
        (p3, "shap_summary.png", "Global SHAP Summary Plot"),
    ]:
        fpath = OUTPUT_DIR / fname
        if fpath.exists():
            col.image(str(fpath), caption=caption, use_container_width=True)
        else:
            col.info(f"`{fname}` not found yet. Run EDA/SHAP script to display.")