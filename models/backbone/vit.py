import torch.nn as nn
import torchvision.models as models


class ViTBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        self.model = models.vit_b_16(weights=weights)

        self.model.heads = nn.Identity()
        self.out_channels = 768

    def forward(self, x):
        return self.model(x)