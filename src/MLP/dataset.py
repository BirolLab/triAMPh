"""Eager, mean-pooled paired embeddings for MLP training and inference."""
import torch
from torch.utils.data import Dataset
from src.utils import labels_from, load_features, read_pairs


class MLPDataset(Dataset):
    def __init__(self, label_file, p_emb_dir, g_emb_dir, p_dim=1280, g_dim=512):
        self.frame = read_pairs(label_file, labeled=True)
        self.features = torch.from_numpy(load_features(self.frame, p_emb_dir, g_emb_dir, p_dim, g_dim))
        self.labels = torch.from_numpy(labels_from(self.frame)).float()
        self.p_dim = p_dim

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        return self.features[index, :self.p_dim], self.features[index, self.p_dim:], self.labels[index], self.frame.Pathogens.iloc[index]

    def get_pos_weight(self):
        positives = self.labels.sum()
        if positives == 0:
            raise ValueError('Training requires positive examples')
        return (len(self) - positives) / positives
