import cv2
import os
from mtcnn import MTCNN

detector = MTCNN()


def detect_faces(image_path, output_dir, min_confidence=0.9):
    """
    Detect and crop faces from an image

    Args:
        image_path: path to image
        output_dir: where to save cropped faces
        min_confidence: filter weak detections
    """

    os.makedirs(output_dir, exist_ok=True)

    img = cv2.imread(image_path)
    if img is None:
        return []

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = detector.detect_faces(rgb)

    saved_faces = []

    for i, res in enumerate(results):
        if res["confidence"] < min_confidence:
            continue

        x, y, w, h = res["box"]

        # Fix negative coords (important)
        x, y = max(0, x), max(0, y)

        face = img[y:y + h, x:x + w]

        # Skip very small faces
        if face.shape[0] < 50 or face.shape[1] < 50:
            continue

        filename = os.path.join(output_dir, f"face_{i}.jpg")
        cv2.imwrite(filename, face)
        saved_faces.append(filename)

    return saved_faces