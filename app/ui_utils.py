import cv2
import numpy as np
import streamlit as st

from inference.visualize import overlay_mask


# -------- Image Loader --------
def load_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return image


# -------- Video Loader --------
def save_uploaded_video(uploaded_file, save_path="temp_video.mp4"):
    with open(save_path, "wb") as f:
        f.write(uploaded_file.read())
    return save_path


# -------- Display Prediction --------
def display_prediction(result):
    label = result["label"]
    confidence = result["confidence"]

    if label == "Fake":
        st.error(f"Prediction: {label} ({confidence:.2f})")
    else:
        st.success(f"Prediction: {label} ({confidence:.2f})")

    if "source" in result:
        st.info(f"Source Model ID: {result['source']}")


# -------- Display Image Result --------
def show_image_result(image, result):
    st.subheader("Result")

    display_prediction(result)

    # Show original
    st.image(image, channels="BGR", caption="Input Image")

    # Show mask if available
    if "mask" in result:
        overlay = overlay_mask(image, result["mask"])
        st.image(overlay, channels="BGR", caption="Manipulation Heatmap")


# -------- Display Video Result --------
def show_video_result(video_path, result):
    st.subheader("Video Result")

    display_prediction(result)

    st.video(video_path)


# -------- Frame Preview --------
def show_frame_preview(video_path, num_frames=5):
    cap = cv2.VideoCapture(video_path)

    frames = []
    count = 0

    while cap.isOpened() and count < num_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frames.append(frame)
        count += 1

    cap.release()

    st.write("Sample Frames:")
    cols = st.columns(len(frames))

    for i, frame in enumerate(frames):
        cols[i].image(frame, channels="BGR")