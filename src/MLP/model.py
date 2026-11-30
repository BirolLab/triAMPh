import torch
import torch.nn as nn


class MLP(nn.Module):
    """Linear block; preserve layer names for the released state dictionaries."""
    def __init__(self, input_size, activation_function, output_size):
        super().__init__()
        self.activation = activation_function
        self.linear = nn.Linear(input_size, output_size)
        self.batch_norm = nn.BatchNorm1d(output_size)
        self.output_size = output_size

    def forward(self, x):
        y = self.linear(x)
        if self.output_size != 1:
            y = self.activation(y)
            y = self.batch_norm(y)
        return y

class triAMPh_MLP(nn.Module):
    """Successively reduce concatenated embedding dimensions by ``divisor``."""
    def __init__(self, embed_dim, activation_function, divisor):
        super().__init__()
        if embed_dim < 2 or divisor < 2:
            raise ValueError("embed_dim and divisor must be at least 2")
        self.mlps = nn.ModuleList()
        current_layer_size = embed_dim
        while current_layer_size != 1:
            if current_layer_size/divisor < 1:
                self.mlps.append(MLP(current_layer_size, activation_function, 1))
                current_layer_size = 1
            else:
                self.mlps.append(MLP(current_layer_size, activation_function, int(current_layer_size/divisor)))
                current_layer_size = int(current_layer_size/divisor)

    def forward(self, p, g):
        y = torch.cat((p, g), dim=1)
        for mlp in self.mlps:
            y = mlp(y)
        return y.flatten()
