from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch

from torch.utils.data import Dataset


class BioSRDataset(Dataset):

    def __init__(self, split):

        self.root = Path("data/biosr")

        self.pairs = pd.read_csv(
            f"data/{split}_pairs.csv"
        )

    def __len__(self):
        return len(self.pairs)

    def load_image(self, path):

        image = tifffile.imread(
            self.root / path
        )

        image = np.squeeze(image)
        image = image.astype(np.float32)

        assert image.shape == (128, 128)
        assert np.isfinite(image).all()

        return torch.from_numpy(
            image.copy()
        ).unsqueeze(0)

    def __getitem__(self, idx):

        row = self.pairs.iloc[idx]

        wf = self.load_image(row["wf"])
        gt = self.load_image(row["gt"])

        return wf, gt


if __name__ == "__main__":

    dataset = BioSRDataset("train")

    wf, gt = dataset[0]

    print("Training samples:", len(dataset))
    print("Input shape:", wf.shape)
    print("Target shape:", gt.shape)
    print("Input range:", wf.min(), wf.max())
    print("Target range:", gt.min(), gt.max())