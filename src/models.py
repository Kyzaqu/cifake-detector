"""Model definitions. Every model takes images in [0, 1] (N, 3, 32, 32) and returns one logit
per image (positive = FAKE). Input normalization is part of the model so that training,
evaluation and perturbation code never has to know which model is used."""
import torch
import torch.nn as nn
import torchvision

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def conv_bn_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SimpleCNN(nn.Module):
    """Custom CNN trained from scratch: 3 blocks of (conv-bn-relu) x2 + max-pool, then an MLP head.
    32x32 -> 16x16 -> 8x8 -> 4x4. About 0.81M parameters."""

    def __init__(self, widths=(32, 64, 128), dropout=0.4):
        super().__init__()
        layers, cin = [], 3
        for i, w in enumerate(widths):
            layers += [conv_bn_relu(cin, w), conv_bn_relu(w, w), nn.MaxPool2d(2), nn.Dropout2d(0.1 * (i + 1))]
            cin = w
        self.norm = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(cin * 4 * 4, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.head(self.features(self.norm(x))).squeeze(1)


class ResNet18Cifar(nn.Module):
    """ImageNet-pretrained ResNet-18 adapted to 32x32 inputs: the first conv uses stride 1 (its
    pretrained 7x7 weights are kept) and the first max-pool is removed, so the final feature
    map is 4x4 instead of 1x1. The 1000-class head is replaced by a single-logit layer."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = torchvision.models.resnet18(weights=weights)
        net.conv1.stride = (1, 1)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(net.fc.in_features, 1)
        self.norm = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.net = net

    def forward(self, x):
        return self.net(self.norm(x)).squeeze(1)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    if name == "simplecnn":
        return SimpleCNN()
    if name == "resnet18":
        return ResNet18Cifar(pretrained=pretrained)
    raise ValueError(f"unknown model {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
