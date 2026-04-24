import torch.nn as nn
from models.localization.unet import UNet


class MultiTaskDeepfakeModel(nn.Module):
    def __init__(self, backbone, feature_dim, num_sources=4):
        super().__init__()

        self.backbone = backbone

        # Detection
        self.detector = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

        # Attribution
        self.attribution = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_sources)
        )

        # Localization
        self.localization = UNet()

    def forward(self, x):
        features = self.backbone(x)

        return {
            "detection": self.detector(features),
            "attribution": self.attribution(features),
            "localization": self.localization(x)
        }