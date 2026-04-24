import cv2
import numpy as np


def overlay_mask(image, mask, alpha=0.5):
    """
    Overlay segmentation mask on image
    """

    mask = (mask > 0.5).astype(np.uint8) * 255
    mask = cv2.resize(mask, (image.shape[1], image.shape[0]))

    heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)

    return overlay