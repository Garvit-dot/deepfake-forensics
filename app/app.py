import streamlit as st

from inference.predict import DeepfakePredictor
from app.ui_utils import (
    load_image,
    save_uploaded_video,
    show_image_result,
    show_video_result,
    show_frame_preview
)


# -------- Page Config --------
st.set_page_config(
    page_title="DeepShield AI",
    page_icon="🛡️",
    layout="wide"
)


# -------- Title --------
st.title("🛡️ DeepShield AI")
st.subheader("Deepfake Detection, Localization & Attribution System")


# -------- Load Model --------
@st.cache_resource
def load_model():
    return DeepfakePredictor("experiments/checkpoints/final_model.pth")


predictor = load_model()


# -------- Sidebar --------
st.sidebar.title("Options")
mode = st.sidebar.radio(
    "Select Input Type",
    ["Image", "Video"]
)


# ==================================================
# 🖼️ IMAGE MODE
# ==================================================
if mode == "Image":

    uploaded_file = st.file_uploader(
        "Upload an Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = load_image(uploaded_file)

        with st.spinner("Analyzing image..."):
            result = predictor.predict_image(image)

        show_image_result(image, result)


# ==================================================
# 🎥 VIDEO MODE
# ==================================================
elif mode == "Video":

    uploaded_file = st.file_uploader(
        "Upload a Video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_file is not None:
        video_path = save_uploaded_video(uploaded_file)

        st.video(video_path)

        # Show preview frames
        show_frame_preview(video_path)

        if st.button("Analyze Video"):
            with st.spinner("Processing video..."):
                result = predictor.predict_video(video_path)

            show_video_result(video_path, result)


# -------- Footer --------
st.markdown("---")
st.markdown(
    "Built with ❤️ using Deep Learning | Multi-task Deepfake Forensics System"
)