import torch
import numpy as np
import random
from torch.utils.data import Subset
from datasets.data_loader import EnergyWeatherDataset
from core_models.evaluator import ModelEvaluator
from optimizers.maha_optimizer import MAHAOptimizer


def main():
    # Reproducibility for prototype comparisons
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 1. Setup Device (GTX 1650)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")

    # 2. Load Dataset
    dataset = EnergyWeatherDataset(
        "energy_dataset.csv", "weather_features.csv", window_size=24
    )

    # Train/Val Split (80/20) using chronological windows for time-series safety
    total_samples = len(dataset)
    train_size = int(0.8 * total_samples)
    val_size = total_samples - train_size

    # Fit scaler on rows covered by train windows only (prevents val leakage)
    dataset.fit_scaler(train_sample_count=train_size)

    train_dataset = Subset(dataset, range(0, train_size))
    val_dataset = Subset(dataset, range(train_size, total_samples))

    # 3. Define Search Space (From Table 2 of the paper)
    search_space = {
        "co": [3, 4],
        "de": [1, 2],
        "f": [32, 64, 128, 256],
        "u": [256, 512, 1024],
        "b": [32, 64, 128],  # Batch Size
        "d": [0.2, 0.3, 0.4, 0.5],  # Dropout
        "k": [4, 6, 8, 10],  # Kernel Size
        "l": [0.0001, 0.001, 0.01],  # Learning Rate
    }

    # 4. Initialize Components
    evaluator = ModelEvaluator(
        train_dataset,
        val_dataset,
        device,
        num_features=dataset.num_features,
        alpha=0.99,
        show_tqdm=False,
    )

    # Pop_size and max_iter kept small for local testing. Increase for final run!
    optimizer = MAHAOptimizer(
        search_space,
        pop_size=10,
        max_iter=50,
        verbose=True,
        window_size=dataset.window_size,
    )

    # 5. Run Search
    best_config, best_fitness = optimizer.optimize(evaluator)
    best_key = optimizer._dict_to_tuple(best_config)
    best_record = optimizer.memory_unit.get(best_key, {})
    best_accuracy = best_record.get("accuracy", None)

    print("\n--- OPTIMIZATION COMPLETE ---")
    print(f"Best Fitness: {best_fitness:.4f}")
    if best_accuracy is not None:
        print(f"Best Accuracy: {best_accuracy:.2f}%")
    else:
        print("Best Accuracy: not available")
    print(f"Best Architecture: {best_config}")
    print(f"Total Unique Models Evaluated: {len(optimizer.memory_unit)}")


if __name__ == "__main__":
    main()
