import os
import cv2


def extract_masks(mask_dir, output_dir):
    """
    Copy/resize masks to match frames
    """

    for root, _, files in os.walk(mask_dir):
        for file in files:
            if not file.endswith(".png"):
                continue

            mask_path = os.path.join(root, file)

            rel_path = os.path.relpath(root, mask_dir)
            save_dir = os.path.join(output_dir, rel_path)

            os.makedirs(save_dir, exist_ok=True)

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            # Normalize mask (0–255)
            mask = (mask > 0).astype("uint8") * 255

            save_path = os.path.join(save_dir, file)
            cv2.imwrite(save_path, mask)

    print("Mask processing complete!")