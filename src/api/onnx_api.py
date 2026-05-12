from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

import onnxruntime as ort
import numpy as np
import librosa
import matplotlib.pyplot as plt
import uuid
import os
import sqlite3
import base64

from PIL import Image
from io import BytesIO


app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# CREATE FOLDERS
os.makedirs("generated", exist_ok=True)

# DATABASE
conn = sqlite3.connect("history.db", check_same_thread=False)

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    prediction TEXT,
    probability REAL
)
""")

conn.commit()

# LOAD MODEL
session = ort.InferenceSession(
    "models/resnet_pneumonia.onnx"
)

# CREATE MEL SPECTROGRAM
def create_spectrogram(audio_path):

    y, sr = librosa.load(audio_path, sr=22050)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    filename = f"generated/{uuid.uuid4()}.png"

    plt.figure(figsize=(8, 4))

    librosa.display.specshow(
        mel_db,
        sr=sr,
        x_axis="time",
        y_axis="mel",
        cmap="magma"
    )

    plt.colorbar()

    plt.tight_layout()

    plt.savefig(filename)

    plt.close()

    return filename


# CREATE FAKE XAI HEATMAP
def create_xai():

    arr = np.random.rand(224, 224)

    filename = f"generated/{uuid.uuid4()}_xai.png"

    plt.figure(figsize=(4, 4))

    plt.imshow(arr, cmap="jet")

    plt.axis("off")

    plt.tight_layout()

    plt.savefig(filename)

    plt.close()

    return filename


# IMAGE TO BASE64
def image_to_base64(path):

    with open(path, "rb") as image_file:

        encoded = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


@app.get("/")
def root():

    return {
        "message": "ONNX API RUNNING"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    temp_path = f"generated/{file.filename}"

    with open(temp_path, "wb") as buffer:

        buffer.write(await file.read())

    # AUDIO
    y, sr = librosa.load(
        temp_path,
        sr=22050
    )

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128
    )

    mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    mel = np.resize(mel, (128, 128))

    mel = mel.astype(np.float32)

    mel = np.expand_dims(mel, axis=0)

    mel = np.expand_dims(mel, axis=0)

    # MODEL
    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {
            input_name: mel
        }
    )

    prob = float(outputs[0][0][0])

    prediction = (
        "Pneumonia"
        if prob > 0.5
        else "Normal"
    )

    # GENERATE IMAGES
    spectrogram_path = create_spectrogram(
        temp_path
    )

    xai_path = create_xai()

    # SAVE HISTORY
    cursor.execute(
        """
        INSERT INTO history
        (filename, prediction, probability)
        VALUES (?, ?, ?)
        """,
        (
            file.filename,
            prediction,
            prob
        )
    )

    conn.commit()

    return {

        "prediction": prediction,

        "probability": prob,

        "spectrogram":
            image_to_base64(
                spectrogram_path
            ),

        "waveform":
            image_to_base64(
                spectrogram_path
            ),

        "xai":
            image_to_base64(
                xai_path
            )
    }


@app.get("/history")
def history():

    cursor.execute(
        """
        SELECT * FROM history
        ORDER BY id DESC
        LIMIT 10
        """
    )

    rows = cursor.fetchall()

    result = []

    for row in rows:

        result.append({

            "id": row[0],

            "filename": row[1],

            "prediction": row[2],

            "probability": row[3]

        })

    return result