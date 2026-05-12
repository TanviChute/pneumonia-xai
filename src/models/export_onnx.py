import torch
import torch.nn as nn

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


dummy_input = torch.randn(
    1,
    1,
    128,
    128
).to(device)


torch.onnx.export(
    model,
    dummy_input,
    "models/resnet_pneumonia.onnx",
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)


print("ONNX Model Exported Successfully")