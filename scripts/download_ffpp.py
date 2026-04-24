import os


def download_ffpp():
    """
    Wrapper for FaceForensics++ official script
    """

    if not os.path.exists("FaceForensics"):
        os.system("git clone https://github.com/ondyari/FaceForensics.git")

    cmd = """
    python FaceForensics/download.py \
        --output_path data/faceforensics/raw \
        --dataset FaceForensics++ \
        --compression c40 \
        --type original manipulated_sequences
    """

    print("Starting FaceForensics++ download...")
    os.system(cmd)
    print("Download complete!")


if __name__ == "__main__":
    download_ffpp()