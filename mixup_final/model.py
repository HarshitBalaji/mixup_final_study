"""Compact train-from-scratch CNN: ~95k parameters."""
import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        if channels not in (1, 3):
            raise ValueError('Only one- or three-channel inputs are supported')
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, 10)

    def embedding(self, x: torch.Tensor):
        return self.pool(self.encoder(x)).flatten(1)

    def forward(self, x: torch.Tensor):
        return self.classifier(self.embedding(x))  # raw logits


def trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
