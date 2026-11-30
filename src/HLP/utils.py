"""HLP architecture defaults from the best inductive validation run."""
META_PATHS = [
    ['is_active', 'is_similar_g'], ['is_susceptable', 'is_similar_p'],
    ['is_similar_p', 'is_active'], ['is_similar_g', 'is_susceptable'],
    ['is_active', 'is_susceptable'], ['is_susceptable', 'is_active'],
]
DEFAULTS = {
    'han_in_size': 256, 'han_hidden_size': 64, 'han_num_heads': 4,
    'han_dropout': 0.5, 'sem_att_size': 128,
    'p_percentile': 15.0, 'g_percentile': 30.0,
    'add_self_embeddings': False, 'add_self_loops': True,
}
