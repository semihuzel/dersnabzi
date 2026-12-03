"""DersCan yuz ifadesi siniflandiricisi: 48x48 gri tonlu goruntu -> 7 duygu.

Kucuk, tarayicida (ONNX Runtime Web) gercek zamanli calisacak kadar hafif bir
VGG tarzi CNN. Her blok: Conv-BN-ReLU x2 + MaxPool + Dropout.
"""
import torch
import torch.nn as nn

EMOTIONS = ["kizgin", "igrenme", "korku", "mutlu", "uzgun", "saskin", "notr"]


def block(cin, cout, drop):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(drop),
    )


class EmotionCNN(nn.Module):
    def __init__(self, n_classes=7, width=32):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            block(1, w, 0.05),          # 48 -> 24
            block(w, w * 2, 0.10),      # 24 -> 12
            block(w * 2, w * 4, 0.15),  # 12 -> 6
            block(w * 4, w * 8, 0.20),  # 6  -> 3
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(w * 8, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


class ExportWrapper(nn.Module):
    """Tarayici icin: girdi [0,1] araliginda gri tonlu, cikti olasiliklar."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.softmax(self.net((x - 0.5) / 0.5), dim=1)
