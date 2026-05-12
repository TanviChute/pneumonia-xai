import torch
import torch.nn as nn

from torchvision import models


class EfficientNetAudioClassifier(nn.Module):

    def __init__(self, num_classes=1):

        super(EfficientNetAudioClassifier, self).__init__()

        self.model = models.efficientnet_b0(
            weights="DEFAULT"
        )

        self.model.features[0][0] = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False
        )

        num_features = self.model.classifier[1].in_features

        self.model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes)
        )

    def forward(self, x):

        return self.model(x)


if __name__ == "__main__":

    model = EfficientNetAudioClassifier()

    dummy_input = torch.randn(
        4,
        1,
        128,
        128
    )

    output = model(dummy_input)

    print(model)

    print("Output Shape:", output.shape)