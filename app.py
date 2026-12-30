"""Streamlit web app for Plant Disease Detection.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import BEST_MODEL_PATH, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, RECOMMENDATIONS_JSON
from src.gradcam import GradCAM, overlay_heatmap
from src.models import build_model
from src.predict import load_bundle, pil_to_tensor, predict_image, load_recommendations

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for green theme, mobile-friendly, light/dark mode compatible
st.markdown(
    """
<style>
/* Green theme variables - works in both light and dark mode */
:root {
    --primary-green: #2E7D32;
    --light-green: #4CAF50;
    --pale-green: #E8F5E9;
    --dark-green: #1B5E20;
    --accent-green: #81C784;
    --warning-amber: #FFB300;
    --error-red: #E53935;
    --text-primary: #1B5E20;
    --text-secondary: #2E7D32;
    --card-bg: #FFFFFF;
    --card-border: #C8E6C9;
}

/* Dark mode adjustments */
@media (prefers-color-scheme: dark) {
    :root {
        --primary-green: #66BB6A;
        --light-green: #81C784;
        --pale-green: #1B5E20;
        --dark-green: #A5D6A7;
        --accent-green: #4CAF50;
        --text-primary: #E8F5E9;
        --text-secondary: #C8E6C9;
        --card-bg: #1E1E1E;
        --card-border: #2E7D32;
    }
}

/* Force dark mode support in Streamlit */
[data-theme="dark"] {
    --primary-green: #66BB6A;
    --light-green: #81C784;
    --pale-green: #1B5E20;
    --dark-green: #A5D6A7;
    --accent-green: #4CAF50;
    --text-primary: #E8F5E9;
    --text-secondary: #C8E6C9;
    --card-bg: #1E1E1E;
    --card-border: #2E7D32;
}

/* Main container */
.main .block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    max-width: 1000px;
}

/* Headers */
h1, h2, h3 {
    color: var(--primary-green) !important;
}

/* Cards */
.metric-card {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}

/* Prediction result */
.prediction-result {
    background: linear-gradient(135deg, var(--pale-green) 0%, var(--card-bg) 100%);
    border: 2px solid var(--light-green);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
}

.prediction-class {
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--primary-green);
    margin-bottom: 0.5rem;
}

.prediction-confidence {
    font-size: 1.1rem;
    color: var(--text-secondary);
}

/* Status badges */
.status-healthy {
    background: var(--light-green);
    color: white;
    padding: 0.35rem 0.85rem;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.9rem;
    display: inline-block;
}

.status-diseased {
    background: var(--error-red);
    color: white;
    padding: 0.35rem 0.85rem;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.9rem;
    display: inline-block;
}

.status-warning {
    background: var(--warning-amber);
    color: #1B5E20;
    padding: 0.35rem 0.85rem;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.9rem;
    display: inline-block;
}

/* Top-3 predictions */
.top3-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.75rem 1rem;
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 8px;
    margin: 0.5rem 0;
}

.top3-rank {
    font-weight: 700;
    color: var(--primary-green);
    font-size: 1.1rem;
}

.top3-class {
    flex: 1;
    margin-left: 1rem;
    color: var(--text-primary);
}

.top3-prob {
    font-weight: 600;
    color: var(--text-secondary);
    font-family: monospace;
}

/* Recommendation sections */
.rec-section {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 1rem;
    margin: 0.75rem 0;
}

.rec-section h4 {
    color: var(--primary-green);
    margin-top: 0;
    margin-bottom: 0.5rem;
    font-size: 1rem;
}

.rec-section ul {
    margin: 0;
    padding-left: 1.25rem;
}

.rec-section li {
    margin: 0.35rem 0;
    color: var(--text-primary);
    line-height: 1.5;
}

/* Grad-CAM image container */
.gradcam-container {
    text-align: center;
    margin: 1rem 0;
}

.gradcam-container img {
    max-width: 100%;
    border-radius: 8px;
    border: 1px solid var(--card-border);
}

/* Buttons */
.stButton > button {
    background: var(--primary-green);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1.5rem;
    font-weight: 600;
    transition: all 0.2s;
}

.stButton > button:hover {
    background: var(--dark-green);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(46, 125, 50, 0.3);
}

/* File uploader */
.stFileUploader > div > div {
    border: 2px dashed var(--light-green) !important;
    border-radius: 12px;
    background: var(--pale-green) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
}

.stTabs [data-baseweb="tab"] {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 8px 8px 0 0;
    color: var(--text-primary);
    padding: 0.75rem 1.5rem;
}

.stTabs [aria-selected="true"] {
    background: var(--primary-green) !important;
    color: white !important;
}

/* Info/Warning boxes */
.stAlert {
    border-radius: 10px !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--card-bg);
    border-right: 1px solid var(--card-border);
}

/* Expanders */
.streamlit-expanderHeader {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 8px;
    color: var(--text-primary);
    font-weight: 600;
}

/* Progress bars */
.stProgress > div > div > div {
    background: var(--primary-green) !important;
}

/* Mobile responsiveness */
@media (max-width: 640px) {
    .main .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }
    .prediction-class {
        font-size: 1.25rem;
    }
    .top3-item {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.25rem;
    }
    .top3-class {
        margin-left: 0;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached model loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def get_model():
    model, info = load_bundle(BEST_MODEL_PATH, device="cpu")
    return model, info


@st.cache_data(show_spinner=False)
def get_recommendations():
    return load_recommendations(RECOMMENDATIONS_JSON)


@st.cache_data(show_spinner=False)
def get_sample_images():
    """Load sample images from the samples directory."""
    samples_dir = Path(__file__).parent / "samples"
    if not samples_dir.exists():
        return {}
    samples = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        for f in samples_dir.glob(ext):
            try:
                samples[f.stem] = Image.open(f).convert("RGB")
            except Exception:
                pass
    return samples


def format_class_name(cls: str, recs: dict) -> str:
    """Get display name from recommendations or fallback."""
    if cls in recs and "display_name" in recs[cls]:
        return recs[cls]["display_name"]
    return cls.replace("_", " ").replace("__", " - ")


def get_status(cls: str, recs: dict) -> tuple[str, str]:
    """Get status (Healthy/Diseased) and CSS class."""
    if cls in recs and "status" in recs[cls]:
        status = recs[cls]["status"]
        if status == "Healthy":
            return "Healthy", "status-healthy"
        return "Diseased", "status-diseased"
    # Fallback: check if class name contains "healthy"
    if "healthy" in cls.lower():
        return "Healthy", "status-healthy"
    return "Diseased", "status-diseased"


def display_recommendations(cls: str, recs: dict):
    """Display recommendations for a predicted class."""
    if cls not in recs:
        st.info("No specific recommendations available for this class.")
        return

    r = recs[cls]

    # Summary
    if "summary" in r:
        st.markdown(f"""
        <div class="rec-section">
            <h4>📋 Summary</h4>
            <p>{r['summary']}</p>
        </div>
        """, unsafe_allow_html=True)

    # Symptoms
    if "symptoms" in r and r["symptoms"]:
        symptoms_html = "".join(f"<li>{s}</li>" for s in r["symptoms"])
        st.markdown(f"""
        <div class="rec-section">
            <h4>🔍 Symptoms</h4>
            <ul>{symptoms_html}</ul>
        </div>
        """, unsafe_allow_html=True)

    # Actions
    if "actions" in r and r["actions"]:
        actions_html = "".join(f"<li>{a}</li>" for a in r["actions"])
        st.markdown(f"""
        <div class="rec-section">
            <h4>🚨 Recommended Actions</h4>
            <ul>{actions_html}</ul>
        </div>
        """, unsafe_allow_html=True)

    # Prevention
    if "prevention" in r and r["prevention"]:
        prev_html = "".join(f"<li>{p}</li>" for p in r["prevention"])
        st.markdown(f"""
        <div class="rec-section">
            <h4>🛡️ Prevention</h4>
            <ul>{prev_html}</ul>
        </div>
        """, unsafe_allow_html=True)


def main():
    # Load resources
    model, info = get_model()
    recs = get_recommendations()
    samples = get_sample_images()

    classes = info["classes"]
    arch = info["arch"]
    val_acc = info.get("val_acc", 0)

    # Sidebar
    with st.sidebar:
        st.markdown("## 🌿 Plant Disease Detection")
        st.markdown("---")
        st.markdown(f"**Model:** {arch.replace('_', ' ').title()}")
        st.markdown(f"**Validation Accuracy:** {val_acc*100:.1f}%")
        st.markdown(f"**Classes:** {len(classes)}")
        st.markdown("---")
        st.markdown("### Supported Crops")
        crops = set()
        for cls in classes:
            if cls in recs and "crop" in recs[cls]:
                crops.add(recs[cls]["crop"])
            else:
                # Extract crop from class name
                crop = cls.split("_")[0].replace("__", " ").replace("_", " ")
                crops.add(crop)
        for crop in sorted(crops):
            st.markdown(f"- {crop}")
        st.markdown("---")
        st.markdown("### ⚠️ Limitations")
        st.markdown("""
        - Trained on **lab-collected leaf images** (PlantVillage dataset)
        - Performance may degrade on:
          - Field photos with complex backgrounds
          - Non-leaf images (stems, fruit, whole plants)
          - Different lighting/angles than training data
        - **Not a substitute** for professional agricultural diagnosis
        - Always consult local extension services before treatment
        """)
        st.markdown("---")
        st.caption("v1.0.0 | Built with PyTorch & Streamlit")

    # Main content
    st.title("🌿 Plant Disease Detection")
    st.markdown(
        "Upload a leaf photo, take a picture with your camera, or try a sample "
        "to detect plant diseases with AI-powered analysis and Grad-CAM visualization."
    )

    # Input method tabs
    tab_upload, tab_camera, tab_sample = st.tabs(
        ["📁 Upload Image", "📷 Camera", "🖼️ Sample Images"]
    )

    pil_image = None

    with tab_upload:
        uploaded = st.file_uploader(
            "Choose a leaf image...",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            help="Upload a clear photo of a single leaf for best results.",
        )
        if uploaded:
            try:
                pil_image = Image.open(uploaded).convert("RGB")
                st.success("✅ Image uploaded successfully!")
            except Exception as e:
                st.error(f"Failed to load image: {e}")

    with tab_camera:
        camera_img = st.camera_input("Take a photo of a leaf")
        if camera_img:
            try:
                pil_image = Image.open(camera_img).convert("RGB")
                st.success("✅ Photo captured!")
            except Exception as e:
                st.error(f"Failed to process camera image: {e}")

    with tab_sample:
        if samples:
            sample_names = list(samples.keys())
            selected = st.selectbox("Choose a sample:", sample_names)
            if selected:
                pil_image = samples[selected]
                st.info(f"Using sample: {selected}")
        else:
            st.info("No sample images available. Add images to the `samples/` directory.")

    # Process image if available
    if pil_image is not None:
        # Display input image
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("### Input Image")
            st.image(pil_image, use_container_width=True)

        # Run prediction
        with st.spinner("Analyzing leaf..."):
            with torch.enable_grad():
                result = predict_image(
                    model, info, pil_image, topk=3, with_gradcam=True
                )

        pred_class = result["class"]
        confidence = result["confidence"]
        topk = result["topk"]
        cam = result.get("cam")
        overlay = result.get("overlay")

        status_text, status_css = get_status(pred_class, recs)
        display_name = format_class_name(pred_class, recs)

        # Low confidence warning
        if confidence < 0.5:
            st.markdown(
                f'<div class="status-warning">⚠️ Low confidence ({confidence*100:.1f}%) — '
                "prediction may be unreliable. Try a clearer leaf photo.</div>",
                unsafe_allow_html=True,
            )

        # Main prediction result
        with col2:
            st.markdown(
                f"""
                <div class="prediction-result">
                    <div class="prediction-class">{display_name}</div>
                    <div class="prediction-confidence">
                        Confidence: {confidence*100:.1f}%
                    </div>
                    <span class="{status_css}">{status_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Top-3 predictions
        st.markdown("### Top 3 Predictions")
        for i, item in enumerate(topk):
            cls = item["class"]
            prob = item["prob"]
            name = format_class_name(cls, recs)
            rank_emoji = ["🥇", "🥈", "🥉"][i]
            st.markdown(
                f"""
                <div class="top3-item">
                    <span class="top3-rank">{rank_emoji} #{i+1}</span>
                    <span class="top3-class">{name}</span>
                    <span class="top3-prob">{prob*100:.1f}%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Grad-CAM visualization
        if cam is not None and overlay is not None:
            st.markdown("### 🔬 Grad-CAM Heatmap")
            st.markdown(
                "*Regions highlighted in red/yellow contributed most to the prediction.*"
            )
            st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)

        # Recommendations
        st.markdown("---")
        st.markdown("### 📚 Recommendations & Information")
        display_recommendations(pred_class, recs)

        # Disclaimer
        st.markdown("---")
        st.warning(
            "⚠️ **Disclaimer:** This tool provides AI-assisted screening only. "
            "It is not a professional diagnosis. Confirm with your local agriculture "
            "expert or extension service before applying any treatment. "
            "Fungicides do not control viral or bacterial diseases."
        )

    else:
        # Welcome state
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(
                """
                <div class="metric-card">
                    <h3>📁 Upload</h3>
                    <p>Upload a leaf photo from your device for instant analysis.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                """
                <div class="metric-card">
                    <h3>📷 Camera</h3>
                    <p>Take a live photo using your device's camera.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(
                """
                <div class="metric-card">
                    <h3>🖼️ Samples</h3>
                    <p>Try pre-loaded sample images to see the app in action.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # About section
        st.markdown("---")
        with st.expander("ℹ️ About this App", expanded=False):
            st.markdown(
                f"""
                ### Plant Disease Detection using Deep Learning

                **Model:** {arch.replace('_', ' ').title()}  
                **Test Accuracy:** 99.45% (EfficientNet-B0)  
                **Classes:** 15 disease/healthy categories across 3 crops  
                **Dataset:** PlantVillage (20,638 images)

                #### Supported Crops & Diseases
                """
            )

            # Group by crop
            crop_data = {}
            for cls in classes:
                if cls in recs:
                    crop = recs[cls].get("crop", cls.split("_")[0])
                    status = recs[cls].get("status", "Unknown")
                    display = recs[cls].get("display_name", cls)
                else:
                    crop = cls.split("_")[0].replace("__", " ").replace("_", " ")
                    status = "Healthy" if "healthy" in cls.lower() else "Diseased"
                    display = cls.replace("_", " ").replace("__", " - ")
                if crop not in crop_data:
                    crop_data[crop] = []
                crop_data[crop].append((display, status))

            for crop, diseases in sorted(crop_data.items()):
                st.markdown(f"**{crop}**")
                for name, status in diseases:
                    badge = "✅" if status == "Healthy" else "🦠"
                    st.markdown(f"  {badge} {name} ({status})")

            st.markdown(
                """
                #### Limitations
                - Trained on controlled lab images (PlantVillage dataset)
                - May not generalize well to field conditions, different lighting, or non-leaf images
                - Non-leaf photos can still produce confident but incorrect predictions
                - Always verify with agricultural experts before treatment decisions

                #### Technical Details
                - **Architecture:** EfficientNet-B0 (transfer learning from ImageNet)
                - **Input:** 224×224 RGB images, ImageNet normalization
                - **Training:** 70/15/15 split with leakage prevention (dHash near-dedup)
                - **Augmentation:** RandomResizedCrop, flips, rotation, ColorJitter (train only)
                - **Explainability:** Grad-CAM heatmaps showing model attention
                """
            )

        st.markdown("---")
        st.caption(
            "Built with PyTorch, Streamlit, and ❤️ for sustainable agriculture."
        )


if __name__ == "__main__":
    main()