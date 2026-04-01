import torch
import torch.nn as nn

# config is a dict with keys: co, de, f, u, b, d, k, l where f and u can be lists of length co and de respectively
class Modular1DCNN(nn.Module):
    def __init__(self, config, in_channels, num_classes, window_size=24):
        super(Modular1DCNN, self).__init__()
        layers = []
        curr_ch = in_channels
        # 1. Dynamic Convolutional Blocks (co)
        for i in range(config["co"]):
            # Filter count (f) and Kernel Size (k)
            f_out = config["f"][i] if isinstance(config["f"], list) else config["f"]
            layers.append(
                nn.Conv1d(curr_ch, f_out, kernel_size=config["k"], padding="same")
            )
            layers.append(nn.BatchNorm1d(f_out))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool1d(2))  # Down-sampling
            curr_ch = f_out

        self.feature_extractor = nn.Sequential(*layers)
        self.flatten = nn.Flatten()

        # 2. Calculate flattened size dynamically
        with torch.no_grad():
            was_training = self.feature_extractor.training
            self.feature_extractor.eval()  # avoid BN batch-stat requirement on dummy pass
            dummy_input = torch.zeros(1, in_channels, window_size)
            flat_size = self.flatten(self.feature_extractor(dummy_input)).shape[1]
            if was_training:
                self.feature_extractor.train()

        # 3. Dynamic Dense Blocks (de)
        dense_layers = []
        curr_units = flat_size

        for i in range(config["de"]):
            u_out = config["u"][i] if isinstance(config["u"], list) else config["u"]
            dense_layers.append(nn.Linear(curr_units, u_out))
            dense_layers.append(nn.BatchNorm1d(u_out))
            dense_layers.append(nn.ReLU())
            dense_layers.append(nn.Dropout(config["d"]))  # Dropout rate (d)
            curr_units = u_out

        # Final Output Layer
        dense_layers.append(nn.Linear(curr_units, num_classes))
        self.classifier = nn.Sequential(*dense_layers)

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.flatten(x)
        return self.classifier(x)
