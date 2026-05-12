import torch
import torch.nn as nn
from torchvision import models


class ResNetAudioClassifier(nn.Module):

    def __init__(self, num_classes=1):

        super(ResNetAudioClassifier, self).__init__()

        self.resnet = models.resnet18(weights="DEFAULT")

        self.resnet.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        num_features = self.resnet.fc.in_features

        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes)
        )

    def forward(self, x):

        return self.resnet(x)


if __name__ == "__main__":

    model = ResNetAudioClassifier()

    dummy_input = torch.randn(4, 1, 128, 128)

    output = model(dummy_input)

    print("Output Shape:", output.shape)