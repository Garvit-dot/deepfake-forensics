import os
import cv2


def extract_frames(video_path, output_dir, frame_rate=5):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    interval = max(int(fps // frame_rate), 1)
    count, saved = 0, 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if count % interval == 0:
            filename = os.path.join(output_dir, f"frame_{saved}.jpg")
            cv2.imwrite(filename, frame)
            saved += 1

        count += 1

    cap.release()


def process_videos(input_dir, output_dir):
    """
    Extract frames from FF++ videos
    """

    for root, _, files in os.walk(input_dir):
        for file in files:
            if not file.endswith(".mp4"):
                continue

            video_path = os.path.join(root, file)

            rel_path = os.path.relpath(root, input_dir)
            save_dir = os.path.join(output_dir, rel_path, file.replace(".mp4", ""))

            extract_frames(video_path, save_dir)

    print("Frame extraction complete!")