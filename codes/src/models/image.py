"""Görüntü modelleri (implementation.md §15.4)."""
import torch.nn as nn
from torchvision import models as tvm


class CNN3(nn.Module):
    """Yazarın 3 bloklu CNN'i: 32/64/128 filtre, 224×224 gri girdi."""

    def __init__(self, filters=(32, 64, 128), p_drop=0.5):
        super().__init__()
        layers, c_in = [], 1
        for c in filters:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_drop), nn.Linear(c_in, 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)


class _Squeeze(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x).squeeze(1)


def build_image_model(name, cfg=None, pretrained=True):
    mc = (cfg or {}).get("models", {}).get(name, {})
    w = (lambda e: e if pretrained else None)
    if name == "cnn3":
        return CNN3(tuple(mc.get("filters", (32, 64, 128))), mc.get("dropout", 0.5))
    p = mc.get("dropout")          # None -> torchvision varsayılanı (mnv3s/effb0: 0.2, densenet121: yok)
    if name == "mnv3s":
        m = tvm.mobilenet_v3_small(weights=w(tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1))
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)
        if p is not None:
            m.classifier[2] = nn.Dropout(p)
    elif name == "effb0":
        m = tvm.efficientnet_b0(weights=w(tvm.EfficientNet_B0_Weights.IMAGENET1K_V1))
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
        if p is not None:
            m.classifier[0] = nn.Dropout(p)
    elif name == "densenet121":
        m = tvm.densenet121(weights=w(tvm.DenseNet121_Weights.IMAGENET1K_V1))
        lin = nn.Linear(m.classifier.in_features, 1)
        m.classifier = nn.Sequential(nn.Dropout(p), lin) if p else lin
    else:
        raise ValueError(name)
    return _Squeeze(m)
