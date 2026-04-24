import torch
from sklearn.metrics import accuracy_score, f1_score


def detection_metrics(preds, targets):
    preds = torch.sigmoid(preds)
    preds = (preds > 0.5).int().cpu().numpy()
    targets = targets.cpu().numpy()

    acc = accuracy_score(targets, preds)
    f1 = f1_score(targets, preds)

    return acc, f1


def iou_score(preds, targets):
    preds = torch.sigmoid(preds)
    preds = (preds > 0.5).float()

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection

    return (intersection / (union + 1e-6)).item()