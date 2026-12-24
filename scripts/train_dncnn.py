import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from models.dncnn import ResidualDnCNN
from scripts.dataset import BioSRDataset


SEED = 42
EPOCHS = 5
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
DEVICE = "cuda"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.backends.cudnn.benchmark = True

# Disable TF32 for the FP32 reference.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

Path("results").mkdir(exist_ok=True)
Path("checkpoints").mkdir(exist_ok=True)

train_dataset = BioSRDataset("train")
val_dataset = BioSRDataset("validation")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

model = ResidualDnCNN().to(DEVICE)

criterion = nn.L1Loss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val = float("inf")
history = []

print("GPU:", torch.cuda.get_device_name(0))
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

for epoch in range(1, EPOCHS + 1):

    start = time.time()

    model.train()

    train_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{EPOCHS}"
    )

    for wf, gt in progress:

        wf = wf.to(DEVICE)
        gt = gt.to(DEVICE)

        optimizer.zero_grad()

        prediction = model(wf)

        loss = criterion(prediction, gt)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * wf.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.5f}"
        )

    train_loss /= len(train_dataset)

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for wf, gt in val_loader:

            wf = wf.to(DEVICE)
            gt = gt.to(DEVICE)

            prediction = model(wf)

            loss = criterion(prediction, gt)

            val_loss += loss.item() * wf.size(0)

    val_loss /= len(val_dataset)

    elapsed = time.time() - start

    print(
        f"\nEpoch {epoch}: "
        f"Train={train_loss:.6f} | "
        f"Val={val_loss:.6f} | "
        f"Time={elapsed:.1f}s"
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "seconds": elapsed
    })

    if val_loss < best_val:

        best_val = val_loss

        torch.save(
            model.state_dict(),
            "checkpoints/dncnn_fp32_best.pth"
        )

        print("Best checkpoint saved.")

    pd.DataFrame(history).to_csv(
        "results/dncnn_training_history.csv",
        index=False
    )

print("\nTraining complete.")
print("Best validation loss:", best_val)
