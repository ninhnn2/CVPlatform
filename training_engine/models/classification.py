"""Built-in classification CNNs: two small from-scratch nets and torchvision backbones."""
from __future__ import annotations

from typing import Callable

import torch.nn as nn
import torchvision.models as tvm

from ..registry import ModelSpec, register_model


class LeNet(nn.Module):
    """LeNet-5 layout for RGB input. An adaptive pool before the classifier lets it
    accept any input of 32 px or more (the original is fixed at 32x32 grayscale)."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, 5), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 5), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(5),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.ReLU(inplace=True),
            nn.Linear(120, 84), nn.ReLU(inplace=True), nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class SimpleCNN(nn.Module):
    """Four conv-BN-ReLU stages with global pooling; a small baseline that trains fast."""

    def __init__(self, num_classes: int, widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        layers: list[nn.Module] = []
        cin = 3
        for w in widths:
            layers += [nn.Conv2d(cin, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            cin = w
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(cin, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def _tv(factory: Callable, weights, head: str) -> Callable[[int, bool], nn.Module]:
    """Torchvision builder that swaps the final Linear (addressed by dotted path) for num_classes."""

    def build(num_classes: int, pretrained: bool) -> nn.Module:
        model = factory(weights=weights if pretrained else None)
        parent = model
        *path, last = head.split(".")
        for part in path:
            parent = getattr(parent, part)
        old = parent[int(last)] if last.isdigit() else getattr(parent, last)
        if pretrained and old.out_features == num_classes:
            return model   # the ImageNet head itself is wanted (model debugger): keep its trained weights
        new = nn.Linear(old.in_features, num_classes)
        if last.isdigit():
            parent[int(last)] = new
        else:
            setattr(parent, last, new)
        return model

    return build


register_model(ModelSpec(
    name="lenet", task="classification", display_name="LeNet-5", family="LeNet",
    description="Classic 5-layer CNN (RGB variant). Best for small images such as 32x32.",
    builder=lambda n, _p: LeNet(n), head_prefixes=("classifier",), default_image_size=32, min_image_size=32,
))
register_model(ModelSpec(
    name="simple_cnn", task="classification", display_name="Custom CNN (4-stage)", family="Custom",
    description="Small conv-BN-ReLU baseline with global average pooling.",
    builder=lambda n, _p: SimpleCNN(n), head_prefixes=("classifier",), default_image_size=64, min_image_size=16,
))

_TV = [
    ("alexnet", "AlexNet", "AlexNet", tvm.alexnet, tvm.AlexNet_Weights.IMAGENET1K_V1, "classifier.6", 224, 64),
    ("vgg16", "VGG16", "VGG", tvm.vgg16, tvm.VGG16_Weights.IMAGENET1K_V1, "classifier.6", 224, 32),
    ("resnet18", "ResNet18", "ResNet", tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1, "fc", 224, 32),
    ("resnet34", "ResNet34", "ResNet", tvm.resnet34, tvm.ResNet34_Weights.IMAGENET1K_V1, "fc", 224, 32),
    ("resnet50", "ResNet50", "ResNet", tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2, "fc", 224, 32),
    ("mobilenet_v2", "MobileNetV2", "MobileNet", tvm.mobilenet_v2, tvm.MobileNet_V2_Weights.IMAGENET1K_V2, "classifier.1", 224, 32),
    ("mobilenet_v3_small", "MobileNetV3-Small", "MobileNet", tvm.mobilenet_v3_small, tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1, "classifier.3", 224, 32),
    ("mobilenet_v3_large", "MobileNetV3-Large", "MobileNet", tvm.mobilenet_v3_large, tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2, "classifier.3", 224, 32),
    ("efficientnet_b0", "EfficientNet-B0", "EfficientNet", tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier.1", 224, 32),
]
for _name, _disp, _fam, _factory, _weights, _head, _size, _min in _TV:
    register_model(ModelSpec(
        name=_name, task="classification", display_name=_disp, family=_fam,
        description=f"torchvision {_disp}; final layer replaced to match the dataset's classes.",
        builder=_tv(_factory, _weights, _head), head_prefixes=(_head,),
        pretrained_available=True, pretrained_source=f"ImageNet-1k ({_weights.name})",
        default_image_size=_size, min_image_size=_min,
    ))
