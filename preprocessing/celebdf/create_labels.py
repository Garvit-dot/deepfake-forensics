import os
import pandas as pd


def create_labels(data_dir, output_csv):
    """
    faces → labels.csv
    """

    data = []

    for label_folder, label in [("Celeb-real", 0), ("Celeb-synthesis", 1)]:
        folder_path = os.path.join(data_dir, label_folder)

        for video in os.listdir(folder_path):
            video_path = os.path.join(folder_path, video)

            for img in os.listdir(video_path):
                img_path = os.path.join(video_path, img)

                data.append({
                    "image_path": img_path,
                    "label": label
                })

    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)

    print(f"Saved {len(df)} samples to {output_csv}")