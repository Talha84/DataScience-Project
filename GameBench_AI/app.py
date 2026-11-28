from pathlib import Path
import pickle
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# GameBench AI | Streamlit application
# Adapted application layer using the supplied model artifacts.
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"

st.set_page_config(
    page_title="GameBench AI | FPS & PC Analyzer",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Consistent dark gaming dashboard styling
st.markdown("""
<style>
    .stApp { background: #0b1020; color: #eef2ff; }
    [data-testid="stSidebar"] { background: #111a2e; }
    .hero {
        padding: 1.35rem 1.6rem; border: 1px solid #263654;
        border-radius: 18px; background: linear-gradient(120deg,#172746,#10182b);
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0; color: #f8fafc; font-size: 2.25rem; }
    .hero p { color: #b9c8df; margin: .45rem 0 0 0; }
    .metric-card {
        background: #121d33; border: 1px solid #263654;
        border-radius: 14px; padding: 1rem;
    }
    .small-note { color: #9fb0ca; font-size: .88rem; }
    div[data-testid="stMetric"] {
        background: #121d33; border: 1px solid #263654;
        padding: 14px; border-radius: 12px;
    }
    .stButton > button[kind="primary"] {
        background: #2563eb; border: 0; border-radius: 10px;
        font-weight: 650;
    }
    hr { border-color: #263654; }
</style>
""", unsafe_allow_html=True)


def clean_label(value):
    """Convert legacy byte-like names into readable labels."""
    value = str(value).strip()
    if (value.startswith("b'") and value.endswith("'")) or (
        value.startswith('b"') and value.endswith('"')
    ):
        value = value[2:-1]
    value = re.sub(r"(?<=[a-z])(?=[0-9])", " ", value, flags=re.I)
    value = value.replace("_", " ")
    return value.title()


@st.cache_resource
def load_assets():
    gpu = pd.read_csv(ASSET_DIR / "gpu_specs_lookup.csv")
    cpu = pd.read_csv(ASSET_DIR / "cpu_specs_lookup.csv")
    model = joblib.load(ASSET_DIR / "fps_model.pkl")
    with open(ASSET_DIR / "game_encoder.pkl", "rb") as f:
        game_encoder = pickle.load(f)
    with open(ASSET_DIR / "model_columns.pkl", "rb") as f:
        model_columns = pickle.load(f)

    gpu["GpuName"] = gpu["GpuName"].map(clean_label)
    cpu["CpuName"] = cpu["CpuName"].map(clean_label)
    return gpu, cpu, model, game_encoder, model_columns


try:
    gpu_df, cpu_df, fps_model, game_encoder, model_columns = load_assets()
except Exception as exc:
    st.error("The model files could not be loaded. Check that the assets folder is complete.")
    st.exception(exc)
    st.stop()


def game_label_map(encoder):
    mapping = {}
    for raw_name in encoder.classes_:
        mapping[clean_label(raw_name)] = raw_name
    return dict(sorted(mapping.items()))


GAME_MAP = game_label_map(game_encoder)
RESOLUTIONS = {
    "720p (HD)": 1,
    "1080p (Full HD)": 2,
    "1440p (QHD)": 3,
    "2160p (4K UHD)": 4,
}


def predict_fps(gpu_name, cpu_name, game_display, resolution_label):
    """Build the same 31-feature row expected by the supplied model."""
    gpu_row = gpu_df.loc[gpu_df["GpuName"] == gpu_name].iloc[0]
    cpu_row = cpu_df.loc[cpu_df["CpuName"] == cpu_name].iloc[0]
    values = {}

    for col in gpu_row.index:
        if col != "GpuName":
            values[col] = pd.to_numeric(gpu_row[col], errors="coerce")
    for col in cpu_row.index:
        if col != "CpuName":
            values[col] = pd.to_numeric(cpu_row[col], errors="coerce")

    raw_game = GAME_MAP[game_display]
    values["GameName_Enc"] = int(game_encoder.transform([raw_game])[0])
    # The training notebook maps HD/FHD/QHD/4K to 1/2/3/4.
    values["GameResolution_Enc"] = RESOLUTIONS[resolution_label]

    input_frame = pd.DataFrame([values]).reindex(columns=model_columns)
    input_frame = input_frame.apply(pd.to_numeric, errors="coerce")
    input_frame = input_frame.fillna(0)
    prediction = float(fps_model.predict(input_frame)[0])
    return max(0.0, prediction)


def performance_label(fps):
    if fps >= 144:
        return "Excellent — high refresh-rate gaming"
    if fps >= 90:
        return "Very smooth"
    if fps >= 60:
        return "Smooth — 60 FPS target reached"
    if fps >= 30:
        return "Playable — lower than 60 FPS"
    return "Low — consider reducing resolution or settings"


def render_prediction_card(title, fps):
    st.subheader(title)
    st.metric("Estimated average FPS", f"{fps:.0f}")
    st.progress(min(max(fps / 240, 0.0), 1.0))
    st.caption(performance_label(fps))


# Header
st.markdown("""
<div class="hero">
  <h1>🎮 GameBench AI</h1>
  <p>Gaming FPS prediction • PC build comparison • Hardware insights</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🕹️ Control Panel")
    st.caption("Choose the hardware and game profile for your analysis.")
    st.markdown("---")
    st.markdown("**Model coverage**")
    st.write(f"GPUs: **{gpu_df['GpuName'].nunique()}**")
    st.write(f"CPUs: **{cpu_df['CpuName'].nunique()}**")
    st.write(f"Games: **{len(GAME_MAP)}**")
    st.markdown("---")
    st.caption("Predictions are estimates based on the supplied trained model and its available hardware/game coverage.")

tab_predict, tab_compare, tab_hardware, tab_about = st.tabs([
    "🚀 FPS Predictor", "⚖️ PC Comparison", "🧩 Hardware Library", "ℹ️ Project & Model"
])

gpu_options = sorted(gpu_df["GpuName"].dropna().unique().tolist())
cpu_options = sorted(cpu_df["CpuName"].dropna().unique().tolist())
game_options = list(GAME_MAP.keys())


with tab_predict:
    st.subheader("Estimate gaming performance")
    st.write("Select your PC components, game and resolution to estimate average FPS.")
    c1, c2 = st.columns(2)
    with c1:
        gpu = st.selectbox("Graphics card (GPU)", gpu_options, key="pred_gpu")
        cpu = st.selectbox("Processor (CPU)", cpu_options, key="pred_cpu")
    with c2:
        game = st.selectbox("Game", game_options, key="pred_game")
        resolution = st.selectbox("Resolution", list(RESOLUTIONS), index=1, key="pred_res")

    if st.button("Predict FPS", type="primary", use_container_width=True, key="predict"):
        try:
            fps = predict_fps(gpu, cpu, game, resolution)
            st.markdown("---")
            left, right = st.columns([1, 1])
            with left:
                render_prediction_card("Your estimated result", fps)
            with right:
                st.markdown("#### Selected configuration")
                st.write(f"**GPU:** {gpu}")
                st.write(f"**CPU:** {cpu}")
                st.write(f"**Game:** {game}")
                st.write(f"**Resolution:** {resolution}")
            st.info("This is a model estimate, not a guaranteed in-game benchmark. Actual FPS varies with game version, drivers, RAM, cooling, background apps and graphics settings.")
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")


with tab_compare:
    st.subheader("Compare two PC configurations")
    st.write("Use the same game and resolution to compare two hardware combinations.")
    shared1, shared2 = st.columns(2)
    with shared1:
        compare_game = st.selectbox("Game for comparison", game_options, key="cmp_game")
    with shared2:
        compare_res = st.selectbox("Resolution", list(RESOLUTIONS), index=1, key="cmp_res")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### 🖥️ Build A")
        gpu_a = st.selectbox("GPU — Build A", gpu_options, key="gpu_a")
        cpu_a = st.selectbox("CPU — Build A", cpu_options, key="cpu_a")
    with col_b:
        st.markdown("### 🖥️ Build B")
        gpu_b = st.selectbox("GPU — Build B", gpu_options, key="gpu_b")
        cpu_b = st.selectbox("CPU — Build B", cpu_options, key="cpu_b")

    if st.button("Compare PC Builds", type="primary", use_container_width=True):
        try:
            fps_a = predict_fps(gpu_a, cpu_a, compare_game, compare_res)
            fps_b = predict_fps(gpu_b, cpu_b, compare_game, compare_res)
            m1, m2, m3 = st.columns(3)
            m1.metric("Build A", f"{fps_a:.0f} FPS")
            m2.metric("Build B", f"{fps_b:.0f} FPS")
            difference = fps_b - fps_a
            m3.metric("Difference (B − A)", f"{difference:+.0f} FPS")
            chart = pd.DataFrame({
                "Configuration": ["Build A", "Build B"],
                "Estimated FPS": [fps_a, fps_b],
            }).set_index("Configuration")
            st.bar_chart(chart)
            winner = "Build A" if fps_a > fps_b else "Build B" if fps_b > fps_a else "Both builds have the same estimate"
            st.success(f"Based on this model, **{winner}** is predicted to perform better for this selection.")
            st.caption("Comparison uses the same prediction model and the same game/resolution for both builds.")
        except Exception as exc:
            st.error(f"Comparison could not be completed: {exc}")


with tab_hardware:
    st.subheader("Explore supported hardware")
    hardware_type = st.radio("Choose component", ["Graphics cards", "Processors"], horizontal=True)
    if hardware_type == "Graphics cards":
        search = st.text_input("Search GPU", placeholder="e.g. RTX, Radeon")
        view = gpu_df.copy()
        view = view[view["GpuName"].str.contains(search, case=False, na=False)] if search else view
        st.dataframe(view, use_container_width=True, hide_index=True)
    else:
        search = st.text_input("Search CPU", placeholder="e.g. Ryzen, Core i7")
        view = cpu_df.copy()
        view = view[view["CpuName"].str.contains(search, case=False, na=False)] if search else view
        st.dataframe(view, use_container_width=True, hide_index=True)


with tab_about:
    st.subheader("About GameBench AI")
    st.markdown("""
    **Purpose:** provide an educational machine-learning interface for estimating gaming FPS from selected CPU, GPU, game and resolution inputs.

    **Current application features**
    - FPS prediction for supported combinations
    - Side-by-side comparison of two PC configurations
    - Searchable CPU and GPU specification tables
    - Resolution selection aligned with the encoding used by the supplied training notebook
    """)
    st.markdown("#### Model information")
    st.write(f"- Model type: **{type(fps_model).__name__}**")
    st.write(f"- Model input features: **{len(model_columns)}**")
    st.write(f"- Available games in encoder: **{len(GAME_MAP)}**")
    st.write(f"- Supported GPUs: **{len(gpu_options)}**")
    st.write(f"- Supported CPUs: **{len(cpu_options)}**")
    st.warning("The ZIP did not include the original `fps_benchmark.csv` training dataset. Therefore this package reuses the supplied trained model and lookup tables; it does not claim to have independently retrained or validated the model. The original training notebook reports a Random Forest model, but its reported score should be independently reproduced before being used in an academic results section.")
    st.markdown("#### Data and academic transparency")
    st.write("This is an adapted student project built using supplied third-party project files. Check the original repository's license and obtain permission if required before redistribution. Credit the original author and clearly identify the parts you changed.")
    st.markdown("[Open original project repository](https://github.com/) — replace this link with the exact source repository URL in your submitted report.")
    st.caption("For academic submission, include your own dataset source, preprocessing, experiments, evaluation metrics and documented contributions.")
