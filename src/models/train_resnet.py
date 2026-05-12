import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets
from torchvision import transforms
from torchvision import models

from torch.utils.data import DataLoader
from torch.utils.data import Subset

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:", device)


transform = transforms.Compose([

    transforms.Grayscale(num_output_channels=1),

    transforms.Resize((128, 128)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5],
        std=[0.5]
    )
])


dataset = datasets.ImageFolder(
    root="data/spectrograms",
    transform=transform
)

print("Classes:", dataset.classes)
print("Total Images:", len(dataset))


indices = list(range(len(dataset)))

targets = dataset.targets

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.2,
    stratify=targets,
    random_state=42
)


train_dataset = Subset(
    dataset,
    train_indices
)

val_dataset = Subset(
    dataset,
    val_indices
)


train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)


model = models.resnet18(weights="DEFAULT")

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

model = model.to(device)


criterion = nn.BCEWithLogitsLoss()
targets_tensor = torch.tensor(
    targets
)

num_negative = (targets_tensor == 0).sum().item()

num_positive = (targets_tensor == 1).sum().item()

pos_weight = torch.tensor(
    [num_negative / num_positive],
    dtype=torch.float32
).to(device)

print("Positive Class Weight:", pos_weight)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)


num_epochs = 5


for epoch in range(num_epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {epoch_loss:.4f}")


model.eval()

correct = 0
total = 0

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        labels = labels.float().unsqueeze(1).to(device)

        outputs = model(images)

        predictions = torch.sigmoid(outputs)

        predictions = (predictions > 0.5).float()

        total += labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


accuracy = 100 * correct / total

print(f"\nValidation Accuracy: {accuracy:.2f}%")


print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions
    )
)


print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        all_labels,
        all_predictions
    )
)


torch.save(
    model.state_dict(),
    "models/resnet_pneumonia.pth"
)

print("\nResNet Model Saved Successfully")