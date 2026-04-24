import os
import gdown


def download_celebdf(save_dir="data/celebdf/raw"):
    os.makedirs(save_dir, exist_ok=True)

    # ⚠️ Replace with actual IDs from official Celeb-DF page
    file_ids = [
        "FILE_ID_1",
        "FILE_ID_2",
    ]

    for i, file_id in enumerate(file_ids):
        url = f"https://drive.google.com/uc?id={file_id}"
        output = os.path.join(save_dir, f"part_{i}.zip")

        print(f"Downloading part {i}...")
        gdown.download(url, output, quiet=False)

    print("Download complete. Extract zip files manually.")


if __name__ == "__main__":
    download_celebdf()