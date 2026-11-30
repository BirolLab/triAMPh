import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, input_size, activation_function, output_size):
        super().__init__()
        self.activation  = activation_function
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
    def __init__(self, embed_dim, activation_function, divisor):
        super().__init__()
        self.mlps = nn.ModuleList()
        self.sigmoid = nn.Sigmoid()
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

