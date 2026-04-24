import cv2


def align_face(image_path, size=(224, 224)):
    """
    Resize and normalize face image

    Args:
        image_path: path to face image
        size: output size

    Returns:
        processed image
    """

    img = cv2.imread(image_path)

    if img is None:
        return None

    # Resize
    img = cv2.resize(img, size)

    # Convert BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img