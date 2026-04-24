import os
import cv2
from preprocessing.face_detector import detect_faces


def process_faces(input_dir, output_dir):
    """
    frames → faces
    """

    for root, _, files in os.walk(input_dir):
        for file in files:
            if not file.endswith(".jpg"):
                continue

            img_path = os.path.join(root, file)

            # Maintain folder structure
            rel_path = os.path.relpath(root, input_dir)
            save_dir = os.path.join(output_dir, rel_path)

            detect_faces(img_path, save_dir)

    print("Face extraction complete!")