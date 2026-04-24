import torch.nn as nn


class DeepfakeDetector(nn.Module):
    def __init__(self, backbone, feature_dim):
        super().__init__()

        self.backbone = backbone

        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)