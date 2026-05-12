from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File

import torch
import torch.nn as nn
import librosa
import numpy as np

from torchvision import models
from torchvision import transforms

from PIL import Image
import matplotlib.pyplot as plt

import io


app = FastAPI(
    title="Pneumonia Detection API"
)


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


def audio_to_spectrogram(audio_bytes):

    temp_audio = "temp.wav"

    with open(temp_audio, "wb") as f:

        f.write(audio_bytes)

    audio, sr = librosa.load(
        temp_audio,
        sr=None
    )

    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=128
    )

    mel_spec_db = librosa.power_to_db(
        mel_spec,
        ref=np.max
    )

    plt.figure(figsize=(4, 4))

    librosa.display.specshow(
        mel_spec_db,
        sr=sr,
        cmap="magma"
    )

    plt.axis("off")

    buffer = io.BytesIO()

    plt.savefig(
        buffer,
        format="png",
        bbox_inches="tight",
        pad_inches=0
    )

    plt.close()

    buffer.seek(0)

    image = Image.open(buffer)

    return image


@app.get("/")
def root():

    return {
        "message": "Pneumonia Detection API Running"
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    audio_bytes = await file.read()

    image = audio_to_spectrogram(audio_bytes)

    input_tensor = transform(image)

    input_tensor = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():

        output = model(input_tensor)

        probability = torch.sigmoid(output).item()

    prediction = (
        "Pneumonia"
        if probability > 0.5
        else "Non_Pneumonia"
    )

    return {
        "prediction": prediction,
        "probability": probability
    }