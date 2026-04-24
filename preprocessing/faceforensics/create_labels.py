import os
import pandas as pd


# Map manipulation types → source labels
SOURCE_MAP = {
    "Deepfakes": 0,
    "Face2Face": 1,
    "FaceSwap": 2,
    "NeuralTextures": 3
}


def create_labels(frames_dir, masks_dir, output_csv):
    data = []

    for root, _, files in os.walk(frames_dir):
        for file in files:
            if not file.endswith(".jpg"):
                continue

            img_path = os.path.join(root, file)

            # Label: fake or real
            label = 1 if "manipulated_sequences" in root else 0

            # Source extraction
            source = 0
            for key in SOURCE_MAP:
                if key in root:
                    source = SOURCE_MAP[key]
                    break

            # Mask path (if exists)
            rel_path = os.path.relpath(root, frames_dir)
            mask_path = os.path.join(masks_dir, rel_path, file.replace(".jpg", ".png"))

            if not os.path.exists(mask_path):
                mask_path = ""

            data.append({
                "image_path": img_path,
                "label": label,
                "mask_path": mask_path,
                "source": source
            })

    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)

    print(f"Saved {len(df)} samples to {output_csv}")