"""Build graph inputs while preserving query order and keeping labels out of the graph."""
import numpy as np
import pandas as pd
import torch
import dgl

from src.utils import labels_from, load_embeddings


class PairGraph:
    def __init__(self, message_pairs, query_pairs, p_emb_dir, g_emb_dir, p_dim=1280, g_dim=512):
        self.frame = query_pairs.reset_index(drop=True)
        known = message_pairs.copy()
        if 'Link' in known or 'Label' in known:
            positive = known.loc[labels_from(known) == 1]
        else:
            positive = known
        positive = positive.drop_duplicates(['ID', 'Pathogens'])
        if set(zip(positive.ID, positive.Pathogens)).intersection(zip(self.frame.ID, self.frame.Pathogens)):
            raise ValueError('Message-passing positive edges overlap query/supervision pairs; remove those known edges to avoid label leakage')
        # Negative context pairs contribute nodes, never active message-passing edges.
        all_pairs = pd.concat([known, self.frame], ignore_index=True)
        peptides = sorted(all_pairs.ID.unique())
        pathogens = sorted(all_pairs.Pathogens.unique())
        p_index = dict(zip(peptides, range(len(peptides))))
        g_index = dict(zip(pathogens, range(len(pathogens))))
        self.peptide_ids = set(peptides)
        self.amp_embeddings = torch.from_numpy(load_embeddings(peptides, p_emb_dir, p_dim))
        self.target_embeddings = torch.from_numpy(load_embeddings(pathogens, g_emb_dir, g_dim))
        counts = {'AMP': len(peptides), 'Target': len(pathogens)}
        p = positive.ID.map(p_index).to_numpy(dtype=np.int64)
        g = positive.Pathogens.map(g_index).to_numpy(dtype=np.int64)
        empty = np.array([], dtype=np.int64)
        self.message_graph = dgl.heterograph({
            ('AMP', 'is_active', 'Target'): (p, g),
            ('Target', 'is_susceptable', 'AMP'): (g, p),
            ('AMP', 'is_similar_p', 'AMP'): (empty, empty),
            ('Target', 'is_similar_g', 'Target'): (empty, empty),
        }, num_nodes_dict=counts)
        self.query_graph = dgl.heterograph({
            ('AMP', 'is_active', 'Target'): (
                self.frame.ID.map(p_index).to_numpy(dtype=np.int64),
                self.frame.Pathogens.map(g_index).to_numpy(dtype=np.int64)),
        }, num_nodes_dict=counts)

    def to(self, device):
        self.amp_embeddings = self.amp_embeddings.to(device)
        self.target_embeddings = self.target_embeddings.to(device)
        self.message_graph = self.message_graph.to(device)
        self.query_graph = self.query_graph.to(device)
        return self
