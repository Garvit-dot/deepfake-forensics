import torch
import cv2
import os
import numpy as np

from models.multitask_model import get_multitask_model
from preprocessing.transforms import get_val_transforms


class DeepfakePredictor:
    def __init__(self, checkpoint_path, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # Load model
        self.model = get_multitask_model("resnet50")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = get_val_transforms()

    def preprocess(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        augmented = self.transform(image=image)
        image = augmented["image"].unsqueeze(0)

        return image.to(self.device)

    def predict_image(self, image_path):
        img = cv2.imread(image_path)

        if img is None:
            raise ValueError("Invalid image")

        tensor = self.preprocess(img)

        with torch.no_grad():
            outputs = self.model(tensor)

        # Detection
        prob = torch.sigmoid(outputs["detection"]).item()
        label = "Fake" if prob > 0.5 else "Real"

        result = {
            "label": label,
            "confidence": prob
        }

        # Attribution
        if "attribution" in outputs:
            source = torch.argmax(outputs["attribution"], dim=1).item()
            result["source"] = source

        # Localization
        if outputs["localization"] is not None:
            mask = torch.sigmoid(outputs["localization"]).cpu().numpy()[0, 0]
            result["mask"] = mask

        return result

    def predict_video(self, video_path, max_frames=20):
        cap = cv2.VideoCapture(video_path)

        results = []
        count = 0

        while cap.isOpened() and count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            tensor = self.preprocess(frame)

            with torch.no_grad():
                outputs = self.model(tensor)

            prob = torch.sigmoid(outputs["detection"]).item()
            results.append(prob)

            count += 1

        cap.release()

        avg_prob = np.mean(results)
        label = "Fake" if avg_prob > 0.5 else "Real"

        return {
            "label": label,
            "confidence": float(avg_prob)
        }