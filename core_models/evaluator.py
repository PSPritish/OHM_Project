import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from .model_builder import Modular1DCNN
from tqdm.auto import tqdm


class ModelEvaluator:
    def __init__(
        self,
        train_dataset,
        val_dataset,
        device,
        num_features,
        num_classes=5,
        alpha=0.99,
        num_workers=0,
        show_tqdm=False,
    ):
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.device = device
        self.num_features = num_features
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = 1 - alpha
        self.num_workers = num_workers
        self.show_tqdm = show_tqdm
        self.loader_cache = {}

        # Boundaries for parameter scaling (Eq. 3)
        self.p_min = 1000
        self.p_max = 2000000

    def _get_loaders(self, batch_size):
        batch_size = int(batch_size)
        if batch_size not in self.loader_cache:
            self.loader_cache[batch_size] = (
                DataLoader(
                    self.train_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    drop_last=True,
                    num_workers=self.num_workers,
                    pin_memory=(self.device.type == "cuda"),
                ),
                DataLoader(
                    self.val_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    drop_last=False,
                    num_workers=self.num_workers,
                    pin_memory=(self.device.type == "cuda"),
                ),
            )
        return self.loader_cache[batch_size]

    def evaluate_config(self, config, epochs=3):
        """Trains the model and returns accuracy and parameter count."""
        train_loader, val_loader = self._get_loaders(config.get("b", 128))
        model = Modular1DCNN(config, self.num_features, self.num_classes).to(
            self.device
        )
        optimizer = optim.Adam(model.parameters(), lr=config["l"])
        criterion = nn.CrossEntropyLoss()

        # Fast Training Loop
        model.train()
        for epoch in range(epochs):
            train_iter = train_loader
            if self.show_tqdm:
                train_iter = tqdm(
                    train_loader,
                    desc=f"Train e{epoch+1}/{epochs}",
                    leave=False,
                )
            for X, y in train_iter:
                X, y = X.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(X), y)
                loss.backward()
                optimizer.step()
                if self.show_tqdm:
                    train_iter.set_postfix(loss=f"{loss.item():.4f}")

        # Validation Loop
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            val_iter = val_loader
            if self.show_tqdm:
                val_iter = tqdm(val_loader, desc="Validate", leave=False)
            for X, y in val_iter:
                X, y = X.to(self.device), y.to(self.device)
                outputs = model(X)
                _, predicted = torch.max(outputs.data, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
                if self.show_tqdm and total > 0:
                    val_iter.set_postfix(acc=f"{(100 * correct / total):.2f}%")

        accuracy = (correct / total) * 100 if total > 0 else 0.0
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        return accuracy, num_params

    def calculate_fitness(self, accuracy, num_params):
        """Eq 4: Combining accuracy and parameter penalty."""
        # Ensure scaled params stay between 0 and 1
        p_scaled = max(
            0, min(1, (num_params - self.p_min) / (self.p_max - self.p_min))
        )
        fitness = (self.alpha * accuracy) + (self.beta * (1 - p_scaled))
        return fitness
