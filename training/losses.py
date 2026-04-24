import torch
import torch.nn as nn
import torch.nn.functional as F


# -------- Detection Loss --------
class DetectionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, preds, targets):
        targets = targets.unsqueeze(1)  # (B → B,1)
        return self.bce(preds, targets)


# -------- Dice Loss --------
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = torch.sigmoid(preds)

        preds = preds.view(-1)
        targets = targets.view(-1)

        intersection = (preds * targets).sum()
        dice = (2. * intersection + self.smooth) / (
            preds.sum() + targets.sum() + self.smooth
        )

        return 1 - dice


# -------- Segmentation Loss --------
class SegmentationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, preds, targets):
        bce_loss = self.bce(preds, targets)
        dice_loss = self.dice(preds, targets)
        return bce_loss + dice_loss


# -------- Attribution Loss --------
class AttributionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, preds, targets):
        return self.ce(preds, targets)


# -------- Combined Multi-task Loss --------
class MultiTaskLoss(nn.Module):
    def __init__(self, lambda_det=1.0, lambda_seg=1.0, lambda_attr=1.0):
        super().__init__()

        self.det_loss = DetectionLoss()
        self.seg_loss = SegmentationLoss()
        self.attr_loss = AttributionLoss()

        self.lambda_det = lambda_det
        self.lambda_seg = lambda_seg
        self.lambda_attr = lambda_attr

    def forward(self, outputs, batch):
        total_loss = 0

        # Detection
        det = self.det_loss(outputs["detection"], batch["label"])
        total_loss += self.lambda_det * det

        # Segmentation (if available)
        if "mask" in batch and outputs["localization"] is not None:
            seg = self.seg_loss(outputs["localization"], batch["mask"])
            total_loss += self.lambda_seg * seg
        else:
            seg = torch.tensor(0.0)

        # Attribution (if available)
        if "source" in batch:
            attr = self.attr_loss(outputs["attribution"], batch["source"])
            total_loss += self.lambda_attr * attr
        else:
            attr = torch.tensor(0.0)

        return total_loss, det, seg, attr