import torch
import torch.nn as nn
import torch.optim as optim

import pandas as pd
import numpy as np
import librosa

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)


class CNNLSTM(nn.Module):

    def __init__(self):

        super(CNNLSTM, self).__init__()

        self.conv1 = nn.Conv1d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool1d(2)

        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        self.fc1 = nn.Linear(64, 32)

        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):

        x = self.conv1(x)

        x = self.relu(x)

        x = self.pool(x)

        x = x.permute(0, 2, 1)

        lstm_out, _ = self.lstm(x)

        x = lstm_out[:, -1, :]

        x = self.fc1(x)

        x = self.relu(x)

        x = self.dropout(x)

        x = self.fc2(x)

        return x


def extract_mfcc_features(file_path, n_mfcc=40):

    audio, sr = librosa.load(file_path, sr=None)

    mfccs = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc
    )

    mfccs_scaled = np.mean(
        mfccs.T,
        axis=0
    )

    return mfccs_scaled


diagnosis_path = Path(
    "data/raw/Respiratory_Sound_Database/Respiratory_Sound_Database/patient_diagnosis.csv"
)

diagnosis_df = pd.read_csv(
    diagnosis_path,
    names=["patient_id", "diagnosis"]
)

diagnosis_df["label"] = diagnosis_df["diagnosis"].apply(
    lambda x: 1 if x == "Pneumonia" else 0
)

diagnosis_dict = dict(
    zip(
        diagnosis_df["patient_id"],
        diagnosis_df["label"]
    )
)


audio_path = Path(
    "data/raw/Respiratory_Sound_Database/Respiratory_Sound_Database/audio_and_txt_files"
)

features = []
labels = []


for file in audio_path.glob("*.wav"):

    patient_id = int(file.name.split("_")[0])

    if patient_id in diagnosis_dict:

        feature = extract_mfcc_features(file)

        label = diagnosis_dict[patient_id]

        features.append(feature)

        labels.append(label)


X = np.array(features)

y = np.array(labels)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)


X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
).unsqueeze(1)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
).unsqueeze(1)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.float32
)


train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

test_dataset = TensorDataset(
    X_test_tensor,
    y_test_tensor
)


train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


model = CNNLSTM().to(device)


positive_count = sum(y_train)

negative_count = len(y_train) - positive_count

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
).to(device)

print("Positive Weight:", pos_weight)


criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


num_epochs = 20


for epoch in range(num_epochs):

    model.train()

    running_loss = 0.0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)

        labels = labels.unsqueeze(1).to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Loss: {epoch_loss:.4f}"
    )


model.eval()

all_preds = []
all_labels = []


with torch.no_grad():

    for inputs, labels in test_loader:

        inputs = inputs.to(device)

        outputs = model(inputs)

        predictions = torch.sigmoid(outputs)

        predictions = (predictions > 0.5).float()

        all_preds.extend(
            predictions.squeeze().cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_preds
    )
)


print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        all_labels,
        all_preds
    )
)


torch.save(
    model.state_dict(),
    "models/cnn_lstm_pneumonia.pth"
)

print("\nCNN-LSTM Model Saved Successfully")