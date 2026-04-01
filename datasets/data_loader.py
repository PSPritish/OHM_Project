import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class EnergyWeatherDataset(Dataset):
    def __init__(self, energy_path, weather_path, window_size=24):
        print("Loading and merging datasets...")

        # 1. Load Data
        df_e = pd.read_csv(energy_path)
        df_w = pd.read_csv(weather_path)

        # 2. Clean Weather Data (Average across cities for the same timestamp)
        # Drop string columns to calculate means safely
        cols_to_drop = [
            "city_name",
            "weather_main",
            "weather_description",
            "weather_icon",
        ]
        df_w_num = df_w.drop(columns=[c for c in cols_to_drop if c in df_w.columns])
        df_w_grouped = df_w_num.groupby("dt_iso").mean(numeric_only=True).reset_index()

        # 3. Merge Datasets on Timestamp
        df_e["time"] = pd.to_datetime(df_e["time"], utc=True)
        df_w_grouped["dt_iso"] = pd.to_datetime(df_w_grouped["dt_iso"], utc=True)

        df = pd.merge(
            df_e, df_w_grouped, left_on="time", right_on="dt_iso", how="inner"
        )

        # 4. Handle Missing Values & Drop Leakage Columns
        # We drop 'price day ahead' because it's essentially the target, and 'time' labels
        drop_cols = [
            "time",
            "dt_iso",
            "price day ahead",
            "generation hydro pumped storage aggregated",
        ]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
        df = df.ffill().fillna(0)  # Forward fill, then fill remaining NaNs with 0

        # 5. Create Target: 5 Price Categories (Quintiles)
        # This matches the 5 classes (N, S, V, F, Q) from the paper's ECG problem
        df["price_cat"] = pd.qcut(df["price actual"], 5, labels=False)
        self.targets = df["price_cat"].values

        # 6. Extract and Scale Features
        feature_df = df.drop(columns=["price actual", "price_cat"])
        self.feature_names = feature_df.columns.tolist()

        self.scaler = StandardScaler()
        self.raw_features = feature_df.values.astype(np.float32)
        self.features = self.raw_features.copy()
        self.window_size = window_size
        self.num_features = self.raw_features.shape[1]

        # Backward-compatible default: scale on all rows unless caller refits
        self.fit_scaler(train_sample_count=None)

        print(
            f"Dataset ready: {len(self.raw_features)} records, {self.num_features} features."
        )

    def fit_scaler(self, train_sample_count=None):
        """Fit scaler on train rows only, then transform full feature table."""
        n_rows = len(self.raw_features)

        if train_sample_count is None:
            train_feature_end = n_rows
        else:
            # Last train sample at idx=t uses rows [t, t+window_size-1]
            train_feature_end = min(n_rows, int(train_sample_count) + self.window_size)
            train_feature_end = max(1, train_feature_end)

        self.scaler.fit(self.raw_features[:train_feature_end])
        self.features = self.scaler.transform(self.raw_features)

    def __len__(self):
        return len(self.features) - self.window_size

    def __getitem__(self, idx):
        # Extract sliding window
        x = self.features[idx : idx + self.window_size]
        y = self.targets[idx + self.window_size]

        # PyTorch 1D-CNN expects input shape: (Channels, Sequence_Length)
        x_tensor = torch.FloatTensor(x).transpose(0, 1)
        y_tensor = torch.LongTensor([y]).squeeze()
        return x_tensor, y_tensor
