import os


class Config:
    # -------- Paths --------
    BASE_DIR = os.getcwd()

    DATA_DIR = "data"
    CELEBDF_CSV = "data/celebdf/labels.csv"
    FFPP_CSV = "data/faceforensics/labels.csv"

    CHECKPOINT_DIR = "experiments/checkpoints"
    LOG_DIR = "experiments/logs"

    # -------- Training --------
    BATCH_SIZE = 8
    EPOCHS = 5
    LR = 1e-4

    DEVICE = "cuda"  # auto fallback in train.py

    # -------- Model --------
    BACKBONE = "resnet50"  # resnet50 | efficientnet_b0 | vit_b_16

    # -------- Multi-task --------
    USE_MASKS = True
    USE_SOURCES = True

    LAMBDA_DET = 1.0
    LAMBDA_SEG = 1.0
    LAMBDA_ATTR = 1.0

    # -------- Misc --------
    NUM_WORKERS = 4
    SAVE_FREQ = 1