"""Liten MNIST-arkitektur med konvolutioner och tensoromvandling av råbilder."""

import numpy as np
import torch
from torch import nn

from mnist_vg.preprocessing import normalize_images

ARCHITECTURE_ID = "mnist_cnn_v1"


class MNISTCNN(nn.Module):
    """Två konvolutionsblock och en liten klassificeringsdel som lämnar råa logits."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be in [0, 1).")
        self.features = nn.Sequential(
            # Konvolutioner lär sig lokala streckmönster med delade vikter.
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),  # Icke-linjäritet med enkla och effektiva gradienter.
            nn.MaxPool2d(2),  # Minska bildstorlek och känslighet för förskjutning.
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),  # Samla rumsliga egenskaper för klassificering.
            nn.ReLU(),
            nn.Dropout(dropout),  # Släck aktiveringar slumpmässigt vid träning.
            nn.Linear(128, 10),  # En rå logit per siffra, för CrossEntropyLoss.
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Omvandla flyttalsbilder med formen [N, 1, 28, 28] till logits med formen [N, 10]."""
        return self.classifier(self.features(images))


def image_tensor(images: np.ndarray) -> torch.Tensor:
    """Återanvänd fast normalisering till 0–1 exakt en gång och lägg till kanaldimensionen."""
    return torch.from_numpy(normalize_images(images)[:, np.newaxis, :, :])


def parameter_count(model: nn.Module) -> int:
    """Räkna träningsbara vikter och biasparametrar oberoende av beräkningsenhet."""
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
