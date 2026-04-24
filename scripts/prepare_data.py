import os

# Import your preprocessing functions
from preprocessing.celebdf.extract_frames import process_dataset
from preprocessing.celebdf.create_labels import create_labels
from preprocessing.celebdf.process_faces import process_faces


def prepare_celebdf():
    print("=== Processing Celeb-DF ===")

    raw_path = "data/celebdf/raw"
    frames_path = "data/celebdf/frames"
    faces_path = "data/celebdf/faces"

    # Step 1: Extract frames
    process_dataset(raw_path, frames_path)

    # Step 2: Extract faces
    process_faces(frames_path, faces_path)

    # Step 3: Create labels
    create_labels(faces_path, "data/celebdf/labels.csv")

    print("Celeb-DF ready!")


def prepare_ffpp():
    print("=== Processing FaceForensics++ ===")

    # You will implement these later if needed
    print("FF++ preprocessing not fully implemented yet.")


if __name__ == "__main__":
    prepare_celebdf()