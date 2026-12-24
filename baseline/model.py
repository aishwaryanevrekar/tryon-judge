"""Small CNN judge: torchvision backbone + multi-label defect head + auxiliary offset/scale/rotation regressor."""
from __future__ import annotations

from core.schema import DEFECTS
from baseline.data import N_AUX

ARCHS = ("resnet18", "mobilenet_v3_small", "mobilenet_v3_large")


def build_model(arch: str = "resnet18", pretrained: bool = False):
    """pretrained=True downloads ImageNet weights (needs internet; used in Colab / the README runs).
    Tests and offline smoke runs use pretrained=False (random init)."""
    import torch.nn as nn
    import torchvision.models as tvm

    if arch == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT if pretrained else None)
        feat = m.fc.in_features
        m.fc = nn.Identity()
    elif arch in ("mobilenet_v3_small", "mobilenet_v3_large"):
        ctor = getattr(tvm, arch)
        w = {"mobilenet_v3_small": tvm.MobileNet_V3_Small_Weights,
             "mobilenet_v3_large": tvm.MobileNet_V3_Large_Weights}[arch].DEFAULT if pretrained else None
        m = ctor(weights=w)
        feat = m.classifier[0].in_features
        m.classifier = nn.Identity()
    else:
        raise ValueError(f"unknown arch {arch}; choose from {ARCHS}")

    class Judge(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = m
            self.drop = nn.Dropout(0.2)
            self.cls = nn.Linear(feat, len(DEFECTS))
            self.aux = nn.Linear(feat, N_AUX)

        def forward(self, x):
            h = self.drop(self.backbone(x))
            return self.cls(h), self.aux(h)

    return Judge()
