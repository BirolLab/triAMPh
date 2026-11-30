from torch.utils.data import Dataset
import pandas as pd
import os
import numpy as np
import torch

class MLPDataset(Dataset):
    def __init__(self, label_file, p_emb_dir=None, g_emb_dir=None):
        self.labels = pd.read_csv(label_file)
        self.g_emb_dir = g_emb_dir
        self.p_emb_dir = p_emb_dir
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        path = os.path.join(self.g_emb_dir, self.labels.loc[idx, "Pathogens"]) + '.npy'
        pathogen = self.labels.loc[idx, "Pathogens"]
        g_emb = np.mean(np.load(path), axis=0)
        path = os.path.join(self.p_emb_dir, self.labels.loc[idx, "ID"]) + '.npy'
        p_emb = np.mean(np.load(path), axis=0)
        label =  self.labels.loc[idx, "Link"]  
        if label == "Positive":
            label = 1
        else:
            label = 0
        return p_emb, g_emb, label, pathogen
    
    def get_pos_weight(self):
        return torch.tensor([len(self.labels[self.labels["Link"] == "Negative"])/len(self.labels[self.labels["Link"] == "Positive"])])