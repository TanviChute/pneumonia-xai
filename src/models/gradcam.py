import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from torchvision import transforms
from torchvision import models


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


model = models.resnet18(weights=None)

model.conv1 = nn.Conv2d(
    in_channels=1,
    out_channels=64,
    kernel_size=7,
    stride=2,
    padding=3,
    bias=False
)

num_features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(num_features, 1)
)

model.load_state_dict(
    torch.load(
        "models/resnet_pneumonia.pth",
        map_location=device
    )
)

model = model.to(device)

model.eval()


transform = transforms.Compose([

    transforms.Grayscale(num_output_channels=1),

    transforms.Resize((128, 128)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])


image_path = (
    "data/spectrograms/Pneumonia/"
)

import os

sample_image = os.listdir(image_path)[0]

full_image_path = (
    image_path + sample_image
)


image = Image.open(full_image_path)

input_tensor = transform(image).unsqueeze(0).to(device)


gradients = []
activations = []


def backward_hook(module, grad_input, grad_output):

    gradients.append(grad_output[0])


def forward_hook(module, input, output):

    activations.append(output)


target_layer = model.layer4[1].conv2

target_layer.register_forward_hook(forward_hook)

target_layer.register_full_backward_hook(backward_hook)


output = model(input_tensor)

prediction = torch.sigmoid(output)

model.zero_grad()

output.backward()


grads = gradients[0]

acts = activations[0]


pooled_grads = torch.mean(
    grads,
    dim=[0, 2, 3]
)


for i in range(acts.shape[1]):

    acts[:, i, :, :] *= pooled_grads[i]


heatmap = torch.mean(
    acts,
    dim=1
).squeeze()


heatmap = np.maximum(
    heatmap.detach().cpu().numpy(),
    0
)

heatmap /= np.max(heatmap)


plt.figure(figsize=(6, 6))

plt.imshow(
    heatmap,
    cmap="jet"
)

plt.colorbar()

plt.title(
    f"Grad-CAM Heatmap\nPrediction Probability: {prediction.item():.4f}"
)

plt.axis("off")

plt.show()