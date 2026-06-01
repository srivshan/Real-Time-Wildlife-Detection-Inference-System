import os
import copy
import mlflow
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.utils.class_weight import compute_class_weight
import numpy as np




DATA_DIR = "small_filtered_dataset"



BATCH_SIZE = 32
IMAGE_SIZE = 300
EPOCHS = 20
LR = 1e-4
NUM_CLASSES = 70

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

MODEL_SAVE_PATH = "best_model.pth"

print("Device:", DEVICE)



train_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        IMAGE_SIZE,
        scale=(0.7, 1.0)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.3,
        hue=0.1
    ),

    transforms.RandomGrayscale(
        p=0.05
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),

    transforms.RandomErasing(
        p=0.25,
        scale=(0.02, 0.15)
    )
])

val_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(IMAGE_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])



train_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "train"),
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "val"),
    transform=val_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

targets = train_dataset.targets

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(targets),
    y=targets
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float
).to(DEVICE)




model = efficientnet_b0(
    weights=EfficientNet_B0_Weights.IMAGENET1K_V1
)

for param in model.features[:4].parameters():
    param.requires_grad = False

for param in model.features[4:].parameters():
    param.requires_grad = True


in_features = model.classifier[1].in_features

model.classifier = nn.Sequential(
    nn.Dropout(0.5),

    nn.Linear(
        in_features,
        512
    ),

    nn.ReLU(),

    nn.BatchNorm1d(512),

    nn.Dropout(0.2),

    nn.Linear(
        512,
        NUM_CLASSES
    )
)

model = model.to(DEVICE)


criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.1
)

optimizer = optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=1e-4,
    weight_decay=1e-4
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)

scaler = torch.cuda.amp.GradScaler()




best_acc = 0.0
best_model = copy.deepcopy(model.state_dict())

mlflow.set_experiment(
    "wildlife_transfer_learning"
)

with mlflow.start_run():

    mlflow.log_params({
        "model": "efficientnet_b0",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES
    })

    for epoch in range(EPOCHS):

        print(
            f"\nEpoch "
            f"{epoch+1}/{EPOCHS}"
        )



        model.train()

        train_loss = 0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader)

        for images, labels in pbar:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

            preds = outputs.argmax(1)

            train_correct += (
                preds == labels
            ).sum().item()

            train_total += labels.size(0)

            pbar.set_postfix({
                "loss":
                loss.item()
            })

        train_acc = (
            train_correct /
            train_total
        )

        model.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(
                    DEVICE
                )

                labels = labels.to(
                    DEVICE
                )

                outputs = model(images)

                preds = outputs.argmax(1)

                val_correct += (
                    preds == labels
                ).sum().item()

                val_total += labels.size(0)

        val_acc = (
            val_correct /
            val_total
        )

        scheduler.step(val_acc)

        print(
            f"Train Acc:"
            f" {train_acc:.4f}"
        )

        print(
            f"Val Acc:"
            f" {val_acc:.4f}"
        )

        mlflow.log_metrics({
            "train_acc":
            train_acc,

            "val_acc":
            val_acc
        }, step=epoch)

        if val_acc > best_acc:

            best_acc = val_acc

            best_model = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                best_model,
                MODEL_SAVE_PATH
            )

            print(
                "Best model saved"
            )

print(
    f"\nBest Accuracy:"
    f" {best_acc:.4f}"
)