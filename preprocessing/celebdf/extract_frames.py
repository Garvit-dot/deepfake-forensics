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


def process_dataset(input_dir, output_dir):
    """
    Processes Celeb-DF dataset:
    raw → frames
    """

    for label_folder in ["Celeb-real", "Celeb-synthesis"]:
        input_path = os.path.join(input_dir, label_folder)
        output_path = os.path.join(output_dir, label_folder)

        os.makedirs(output_path, exist_ok=True)

        for video_file in os.listdir(input_path):
            video_path = os.path.join(input_path, video_file)

            if not video_file.endswith(".mp4"):
                continue

            video_name = os.path.splitext(video_file)[0]
            save_dir = os.path.join(output_path, video_name)

            extract_frames(video_path, save_dir)

    print("Frame extraction complete!")