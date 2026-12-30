"""Model definitions: baseline CNN, EfficientNet-B0 and ResNet50."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tv_models

ARCHS = ("baseline_cnn", "efficientnet_b0", "resnet50")


class BaselineCNN(nn.Module):
    """Small VGG-style CNN trained from scratch, 4 conv blocks (~0.4M params)."""

    def __init__(self, num_classes: int = 15, dropout: float = 0.3):
        super().__init__()
        blocks = []
        in_ch = 3
        for out_ch in (32, 64, 128, 256):
            blocks += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def build_model(arch: str, num_classes: int = 15, pretrained: bool = True) -> nn.Module:
    if arch == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if arch == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.2, inplace=True), nn.Linear(in_features, num_classes))
        return model
    if arch == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unknown architecture: {arch}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_backbone_trainable(arch: str, model: nn.Module, trainable: bool) -> None:
    """Freeze / unfreeze the feature extractor, keeping the head trainable."""
    for p in model.parameters():
        p.requires_grad = trainable
    if not trainable:
        if arch == "efficientnet_b0":
            head = model.classifier
        elif arch == "resnet50":
            head = model.fc
        else:
            return
        for p in head.parameters():
            p.requires_grad = True


def head_parameters(arch: str, model: nn.Module):
    if arch == "efficientnet_b0":
        return list(model.classifier.parameters())
    if arch == "resnet50":
        return list(model.fc.parameters())
    return list(model.parameters())


def backbone_parameters(arch: str, model: nn.Module):
    head_ids = {id(p) for p in head_parameters(arch, model)}
    return [p for p in model.parameters() if id(p) not in head_ids]
