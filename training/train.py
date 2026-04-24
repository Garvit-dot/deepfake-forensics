import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.dataset import DeepfakeDataset
from preprocessing.transforms import get_train_transforms
from models.multitask_model import get_multitask_model
from training.losses import MultiTaskLoss
from training.metrics import detection_metrics


def train_model(
    csv_file,
    epochs=5,
    batch_size=8,
    lr=1e-4,
    device="cuda"
):
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    # -------- Dataset --------
    dataset = DeepfakeDataset(
        csv_file=csv_file,
        transform=get_train_transforms(),
        use_masks=True,
        use_sources=True
    )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # -------- Model --------
    model = get_multitask_model("resnet50")
    model.to(device)

    # -------- Loss + Optimizer --------
    criterion = MultiTaskLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # -------- Training Loop --------
    for epoch in range(epochs):
        model.train()

        total_loss = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")

        for batch in pbar:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            if "mask" in batch:
                batch["mask"] = batch["mask"].to(device)

            if "source" in batch:
                batch["source"] = batch["source"].to(device)

            # Forward
            outputs = model(images)

            # Loss
            loss, det, seg, attr = criterion(outputs, batch)

            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Metrics
            acc, f1 = detection_metrics(outputs["detection"], labels)

            pbar.set_postfix({
                "loss": loss.item(),
                "acc": acc,
                "f1": f1
            })

        print(f"Epoch {epoch+1} Loss: {total_loss / len(loader):.4f}")

    return model