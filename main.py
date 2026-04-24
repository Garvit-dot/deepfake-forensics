import argparse
import os

from utils.config import Config
from utils.logger import get_logger
from training.train import train_model
from utils.checkpoint import load_checkpoint

# Optional (only if you want pipeline automation)
from scripts.prepare_data import prepare_celebdf


def main(args):
    logger = get_logger()

    logger.info("=== Deepfake Forensics System Started ===")

    # -------- Prepare Data --------
    if args.prepare:
        logger.info("Preparing dataset...")
        prepare_celebdf()

    # -------- Training --------
    if args.train:
        logger.info("Starting training...")

        model = train_model(
            csv_file=Config.CELEBDF_CSV,
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            lr=Config.LR,
            device=Config.DEVICE
        )

        # Save final model
        save_path = os.path.join(
            Config.CHECKPOINT_DIR,
            "final_model.pth"
        )

        from utils.checkpoint import save_checkpoint
        save_checkpoint(model, None, Config.EPOCHS, save_path)

        logger.info("Training complete!")

    # -------- Resume Training --------
    if args.resume:
        logger.info("Resuming training...")

        from models.multitask_model import get_multitask_model
        import torch

        model = get_multitask_model(Config.BACKBONE)
        optimizer = torch.optim.Adam(model.parameters(), lr=Config.LR)

        checkpoint_path = args.resume

        start_epoch = load_checkpoint(checkpoint_path, model, optimizer)

        logger.info(f"Resumed from epoch {start_epoch}")

        # Continue training
        train_model(
            csv_file=Config.CELEBDF_CSV,
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            lr=Config.LR,
            device=Config.DEVICE
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--prepare", action="store_true", help="Prepare dataset")
    parser.add_argument("--train", action="store_true", help="Train model")
    parser.add_argument("--resume", type=str, help="Resume from checkpoint")

    args = parser.parse_args()

    main(args)