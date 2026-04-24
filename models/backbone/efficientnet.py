import torch
import torch.nn as nn
import torchvision.models as models


class EfficientNetBackbone(nn.Module):
    def __init__(self, model_name="efficientnet_b0", pretrained=True, freeze=False):
        super().__init__()

        if model_name == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.model = models.efficientnet_b0(weights=weights)
            self.out_channels = 1280
        else:
            raise ValueError("Unsupported EfficientNet")

        self.features = self.model.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        if freeze:
            for p in self.features.parameters():
                p.requires_grad = False

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)