import torch
import torch.nn as nn
import torchvision.models as models


class ResNetBackbone(nn.Module):
    def __init__(self, model_name="resnet50", pretrained=True, freeze=False):
        super().__init__()

        if model_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.model = models.resnet18(weights=weights)
            self.out_channels = 512

        elif model_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            self.model = models.resnet50(weights=weights)
            self.out_channels = 2048

        else:
            raise ValueError("Unsupported ResNet")

        self.features = nn.Sequential(*list(self.model.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        if freeze:
            for p in self.features.parameters():
                p.requires_grad = False

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)