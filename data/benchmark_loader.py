import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional


class StandardBenchmarkDataset(Dataset):
    """Standard Time Series Benchmark Dataset (ETTh1, ETTm1, Weather, Electricity).

    Adheres strictly to the standard train/val/test splitting and standardization
    protocol from Informer, Autoformer, PatchTST, and Mamba4TS.
    """

    def __init__(
        self,
        csv_path: str,
        split: str = "train",
        seq_len: int = 96,
        pred_len: int = 96,
        scale: bool = True,
        scaler: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ):
        assert split in ["train", "val", "test"], f"Invalid split {split}"
        self.seq_len = seq_len
        self.pred_len = pred_len

        # Read CSV
        df = pd.read_csv(csv_path)
        # Drop date column, keep numerical features
        data_raw = df.iloc[:, 1:].values.astype(np.float32)

        # ETT hourly and 15-minute datasets cover the same calendar periods,
        # but the latter has four samples per hour.
        samples_per_day = 96 if os.path.basename(csv_path).lower().startswith("ettm") else 24
        n_train = 12 * 30 * samples_per_day
        n_val = 4 * 30 * samples_per_day
        n_test = 4 * 30 * samples_per_day

        border1s = [0, n_train - seq_len, n_train + n_val - seq_len]
        border2s = [n_train, n_train + n_val, n_train + n_val + n_test]

        split_dict = {"train": 0, "val": 1, "test": 2}
        idx = split_dict[split]
        s_begin = border1s[idx]
        s_end = min(border2s[idx], len(data_raw))

        # Fit scaler ONLY on training split to prevent test data leakage
        if scale:
            if scaler is None:
                train_data = data_raw[0:n_train]
                self.mean = train_data.mean(axis=0, keepdims=True)
                self.std = train_data.std(axis=0, keepdims=True) + 1e-6
            else:
                self.mean, self.std = scaler
            self.data = (data_raw[s_begin:s_end] - self.mean) / self.std
        else:
            self.mean = np.zeros((1, data_raw.shape[1]))
            self.std = np.ones((1, data_raw.shape[1]))
            self.data = data_raw[s_begin:s_end]

        self.total_len = len(self.data) - seq_len - pred_len + 1

    def __len__(self) -> int:
        return max(0, self.total_len)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s_begin = idx
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        x = torch.from_numpy(self.data[s_begin:s_end])
        y = torch.from_numpy(self.data[r_begin:r_end])
        return x, y


def get_etth1_loaders(
    csv_path: str = "data/datasets/ETTh1.csv",
    seq_len: int = 96,
    pred_len: int = 96,
    batch_size: int = 32,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Builds Train, Val, and Test DataLoaders for ETTh1."""
    train_ds = StandardBenchmarkDataset(csv_path, split="train", seq_len=seq_len, pred_len=pred_len)
    scaler = (train_ds.mean, train_ds.std)

    val_ds = StandardBenchmarkDataset(csv_path, split="val", seq_len=seq_len, pred_len=pred_len, scaler=scaler)
    test_ds = StandardBenchmarkDataset(csv_path, split="test", seq_len=seq_len, pred_len=pred_len, scaler=scaler)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    num_channels = train_ds.data.shape[1]
    return train_loader, val_loader, test_loader, num_channels
