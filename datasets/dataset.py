import os
import cv2
import torch
import pandas as pd
from torch.utils.data import Dataset


class DeepfakeDataset(Dataset):
    """
    Unified Dataset for:
    - Celeb-DF (image + label)
    - FaceForensics++ (image + label + mask + source)
    """

    def __init__(
        self,
        csv_file,
        transform=None,
        use_masks=False,
        use_sources=False
    ):
        self.df = pd.read_csv(csv_file)

        # Clean missing values
        self.df.fillna("", inplace=True)

        self.transform = transform
        self.use_masks = use_masks
        self.use_sources = use_sources

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # -------- Load Image --------
        img_path = row["image_path"]

        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Image not found: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # -------- Load Label --------
        label = torch.tensor(row["label"], dtype=torch.float32)

        # -------- Load Mask (Optional) --------
        mask = None
        if self.use_masks and row.get("mask_path", "") != "":
            mask_path = row["mask_path"]

            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                mask = mask.astype("float32") / 255.0

        # -------- Load Source (Optional) --------
        source = None
        if self.use_sources and "source" in row:
            source = torch.tensor(int(row["source"]), dtype=torch.long)

        # -------- Apply Transforms --------
        if self.transform:
            if mask is not None:
                augmented = self.transform(image=image, mask=mask)
                image = augmented["image"]
                mask = augmented["mask"]
            else:
                augmented = self.transform(image=image)
                image = augmented["image"]

        # -------- Ensure Tensor Types --------
        if mask is not None:
            mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        sample = {
            "image": image,
            "label": label
        }

        if mask is not None:
            sample["mask"] = mask

        if source is not None:
            sample["source"] = source

        return sample