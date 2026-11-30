"""Frozen base predictors and the ordered inputs to the ensemble meta-learner."""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.HLP.utils import DEFAULTS as HLP_DEFAULTS, META_PATHS
from src.utils import DATA, load_features, read_config

FEATURE_ORDER = ('xgboost', 'mlp', 'hlp')
SCORE_COLUMNS = ('XGBoost Score', 'MLP Score', 'HLP Score')
FAMILIES = {'xgboost': 'XGBoost', 'mlp': 'MLP', 'hlp': 'HLP'}
WEIGHT_FILES = {'xgboost': 'XGBoost.json', 'mlp': 'MLP.pth', 'hlp': 'HLP.pth'}


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def validate_metalearner(model):
    if not callable(getattr(model, 'predict_proba', None)):
        raise ValueError('The meta-learner must provide predict_proba')
    if getattr(model, 'n_features_in_', None) != len(FEATURE_ORDER):
        raise ValueError('The meta-learner must accept 3 features in XGBoost, MLP, HLP order')
    if not np.array_equal(getattr(model, 'classes_', []), [0, 1]):
        raise ValueError('The meta-learner must have binary classes [0, 1]')


def ensemble_probabilities(model, features):
    validate_metalearner(model)
    features = np.asarray(features)
    if features.ndim != 2 or features.shape[1] != 3:
        raise ValueError('Expected an N x 3 matrix in XGBoost, MLP, HLP order')
    if not np.isfinite(features).all() or np.any((features < 0) | (features > 1)):
        raise ValueError('Base-model scores must be finite probabilities in [0, 1]')
    probabilities = np.asarray(model.predict_proba(features))
    if probabilities.shape != (len(features), 2):
        raise ValueError('The meta-learner must return one binary probability pair per input row')
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('The meta-learner returned invalid probabilities')
    return probabilities[:, 1]


def _metadata_path(value, directory):
    path = Path(value)
    return path if path.is_absolute() else directory / path


def resolve_base_specs(args, metadata=None, metadata_directory=None):
    """Resolve explicit overrides, saved ensemble settings, or released defaults."""
    saved = (metadata or {}).get('base_models', {})
    specs = {}
    for key in FEATURE_ORDER:
        explicit_weights = getattr(args, key + '_weights')
        explicit_config = getattr(args, key + '_config')
        entry = saved.get(key) if explicit_weights is None else None
        if entry:
            weights = _metadata_path(entry['weights'], metadata_directory)
        else:
            weights = explicit_weights or DATA / 'weights' / WEIGHT_FILES[key]
        weights = weights.resolve()
        default_config = {
            'model': FAMILIES[key], 'prot_emb_size': args.prot_emb_size,
            'gen_emb_size': args.gen_emb_size, 'parameters': {},
        }
        if key == 'mlp':
            default_config['parameters'] = {'divisor': args.mlp_divisor}
        elif key == 'hlp':
            default_config['parameters'] = {'meta_paths': META_PATHS, **HLP_DEFAULTS}
        if entry and explicit_config is None:
            config = entry['configuration']
        else:
            config = read_config(SimpleNamespace(weights=weights, config=explicit_config), FAMILIES[key]) or default_config
        if config.get('model') != FAMILIES[key]:
            raise ValueError(f'Incorrect base configuration for {FAMILIES[key]}')
        for dimension in ('prot_emb_size', 'gen_emb_size'):
            if not isinstance(config.get(dimension), int) or config[dimension] < 1:
                raise ValueError(f'{FAMILIES[key]} configuration needs a positive {dimension}')
        if not weights.is_file():
            raise FileNotFoundError(f'Missing {FAMILIES[key]} checkpoint: {weights}')
        if entry and entry.get('sha256') and sha256(weights) != entry['sha256']:
            raise ValueError(f'{FAMILIES[key]} checkpoint has changed since this meta-learner was trained: {weights}')
        specs[key] = {'weights': weights, 'configuration': config}
        if key == 'hlp':
            if args.projector_weights is not None:
                projector = args.projector_weights
            elif entry:
                projector = _metadata_path(entry['projector_weights'], metadata_directory)
            else:
                projector = weights.parent / 'HLP_projection_matrices.pth'
            projector = projector.resolve()
            if not projector.is_file():
                raise FileNotFoundError(f'Missing HLP projector checkpoint: {projector}')
            if entry and args.projector_weights is None and entry.get('projector_sha256') and sha256(projector) != entry['projector_sha256']:
                raise ValueError(f'HLP projector has changed since this meta-learner was trained: {projector}')
            specs[key]['projector_weights'] = projector
    sizes = {(entry['configuration']['prot_emb_size'], entry['configuration']['gen_emb_size']) for entry in specs.values()}
    if len(sizes) != 1:
        raise ValueError('All three base models must use the same peptide and pathogen feature dimensions')
    return specs


class BasePredictors:
    """Load the selected base models once and reuse their existing inference code."""
    def __init__(self, specs, protein_emb_dir, genomic_emb_dir, device='auto', batch_size=32):
        import torch
        from xgboost import XGBClassifier
        from src.MLP.model import triAMPh_MLP
        from src.HLP.model import Projector, triAMPh

        self.specs = specs
        self.protein_emb_dir = protein_emb_dir
        self.genomic_emb_dir = genomic_emb_dir
        self.batch_size = batch_size
        self.device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
        mlp_config = specs['mlp']['configuration']
        hlp_config = specs['hlp']['configuration']
        self.p_dim, self.g_dim = mlp_config['prot_emb_size'], mlp_config['gen_emb_size']
        self.xgboost = XGBClassifier()
        self.xgboost.load_model(specs['xgboost']['weights'])
        if self.xgboost.n_features_in_ != self.p_dim + self.g_dim:
            raise ValueError('XGBoost feature count does not match the configured embedding dimensions')
        if not np.array_equal(self.xgboost.classes_, [0, 1]):
            raise ValueError('XGBoost must have binary classes [0, 1]')
        self.mlp = triAMPh_MLP(self.p_dim + self.g_dim, torch.nn.ReLU(), mlp_config['parameters']['divisor']).to(self.device)
        self.mlp.load_state_dict(torch.load(specs['mlp']['weights'], map_location=self.device, weights_only=True))
        self.mlp.eval()
        self.projector = Projector(self.p_dim, self.g_dim, hlp_config['parameters']['han_in_size']).to(self.device)
        self.hlp = triAMPh(**hlp_config['parameters']).to(self.device)
        self.projector.load_state_dict(torch.load(specs['hlp']['projector_weights'], map_location=self.device, weights_only=True))
        self.hlp.load_state_dict(torch.load(specs['hlp']['weights'], map_location=self.device, weights_only=True))
        self.projector.eval()
        self.hlp.eval()

    def scores(self, frame, message_passing):
        import torch
        from src.MLP.cli import probabilities
        from src.HLP.cli import graph_scores
        from src.HLP.dataset import PairGraph

        features = load_features(frame, self.protein_emb_dir, self.genomic_emb_dir, self.p_dim, self.g_dim)
        xgboost_scores = self.xgboost.predict_proba(features)[:, 1]
        mlp_scores = probabilities(self.mlp, features, self.p_dim, self.batch_size, self.device)
        graph = PairGraph(message_passing, frame, self.protein_emb_dir, self.genomic_emb_dir, self.p_dim, self.g_dim).to(self.device)
        with torch.no_grad():
            hlp_scores = torch.sigmoid(graph_scores(self.hlp, self.projector, graph, self.device)).cpu().numpy()
        # This order is part of the saved meta-learner's contract.
        return np.column_stack((xgboost_scores, mlp_scores, hlp_scores))

    def metadata(self, output_directory):
        output_directory = Path(output_directory).resolve()
        entries = {}
        for name, spec in self.specs.items():
            entries[name] = {
                'weights': os.path.relpath(spec['weights'], output_directory),
                'sha256': sha256(spec['weights']), 'configuration': spec['configuration'],
            }
            if name == 'hlp':
                entries[name]['projector_weights'] = os.path.relpath(spec['projector_weights'], output_directory)
                entries[name]['projector_sha256'] = sha256(spec['projector_weights'])
        return entries
