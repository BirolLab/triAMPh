"""CSV, embedding and evaluation helpers shared by standalone predictors."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn import metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def probability(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError('must be between 0 and 1')
    return value


def positive_float(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('must be finite and greater than zero')
    return value


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def read_pairs(path, labeled=False):
    """Keep literal identifiers and input row order, including repeated pairs."""
    frame = pd.read_csv(path, dtype={'ID': str, 'Pathogens': str}, keep_default_na=False)
    missing = {'ID', 'Pathogens'} - set(frame.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    if frame.empty or (frame[['ID', 'Pathogens']] == '').any().any():
        raise ValueError(f'{path}: expected nonempty peptide and pathogen identifiers')
    frame = frame.loc[:, ~frame.columns.str.startswith('Unnamed:')].copy()
    if labeled:
        frame['Label'] = labels_from(frame)
    return frame.reset_index(drop=True)


def labels_from(frame):
    labels = None
    if 'Label' in frame:
        labels = pd.to_numeric(frame.Label, errors='coerce')
        if not labels.isin([0, 1]).all():
            raise ValueError('Label must contain only 0 or 1')
    if 'Link' in frame:
        links = frame.Link.astype(str).str.strip().str.lower().map({'positive': 1, 'negative': 0})
        if links.isna().any():
            raise ValueError('Link must contain only Positive or Negative')
        if labels is not None and not np.array_equal(labels, links):
            raise ValueError('Label and Link disagree')
        labels = links
    if labels is None:
        raise ValueError('Labeled CSVs need Label (0/1) or Link (Positive/Negative)')
    return labels.to_numpy(dtype=np.int64)


def load_embeddings(ids, directory, dimension):
    vectors = []
    for identifier in ids:
        path = Path(directory) / f'{identifier}.npy'
        if not path.is_file():
            raise FileNotFoundError(f'Missing embedding: {path}')
        array = np.load(path, allow_pickle=False)
        if array.ndim < 1 or array.shape[-1] != dimension or array.size == 0:
            raise ValueError(f'{path}: expected (..., {dimension}), got {array.shape}')
        vector = array.reshape(-1, dimension).mean(axis=0).astype(np.float32)
        if not np.isfinite(vector).all():
            raise ValueError(f'{path}: embedding contains nonfinite values')
        vectors.append(vector)
    return np.stack(vectors)


def load_features(frame, p_emb_dir, g_emb_dir, p_dim=1280, g_dim=512):
    peptides, pathogens = frame.ID.unique(), frame.Pathogens.unique()
    p_vectors = load_embeddings(peptides, p_emb_dir, p_dim)
    g_vectors = load_embeddings(pathogens, g_emb_dir, g_dim)
    p_index = dict(zip(peptides, range(len(peptides))))
    g_index = dict(zip(pathogens, range(len(pathogens))))
    return np.concatenate((p_vectors[frame.ID.map(p_index)], g_vectors[frame.Pathogens.map(g_index)]), axis=1)


def calculate_macro_f1(labels, predictions, pathogens):
    pathogens = np.asarray(pathogens)
    return float(np.mean([
        metrics.f1_score(np.asarray(labels)[pathogens == p], np.asarray(predictions)[pathogens == p], zero_division=0)
        for p in np.unique(pathogens)
    ]))


def calculate_metrics(labels, scores, pathogens, threshold=0.5):
    labels, scores = np.asarray(labels), np.asarray(scores).reshape(-1)
    predictions = (scores >= threshold).astype(int)
    return {
        'Accuracy': float(metrics.accuracy_score(labels, predictions)),
        'Precision': float(metrics.precision_score(labels, predictions, zero_division=0)),
        'Recall': float(metrics.recall_score(labels, predictions, zero_division=0)),
        'F1': float(metrics.f1_score(labels, predictions, zero_division=0)),
        'MacroF1': calculate_macro_f1(labels, predictions, pathogens),
        'MCC': float(metrics.matthews_corrcoef(labels, predictions)),
        'AUROC': float(metrics.roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None,
        'AVP': float(metrics.average_precision_score(labels, scores)) if np.any(labels == 1) else None,
    }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def save_predictions(frame, scores, output, threshold=0.5, labeled=False):
    scores = np.asarray(scores).reshape(-1)
    if len(scores) != len(frame) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Expected one finite probability in [0, 1] per input row')
    result = frame.copy()
    result['Prediction Score'] = scores
    result['Prediction'] = (scores >= threshold).astype(int)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    if labeled:
        report = calculate_metrics(labels_from(frame), scores, frame.Pathogens, threshold)
        write_json(output.with_suffix('.metrics.json'), report)
        print(json.dumps(report, indent=2))
    print(f'Predictions saved to {output}')
    return result


def validate_training_labels(frame):
    if set(labels_from(frame)) != {0, 1}:
        raise ValueError('Training data must contain both positive and negative pairs')


def check_disjoint(train, validation):
    if set(zip(train.ID, train.Pathogens)).intersection(zip(validation.ID, validation.Pathogens)):
        raise ValueError('Training and validation CSVs contain overlapping peptide-pathogen pairs')


def parser_for(family, action):
    parser = argparse.ArgumentParser(description=f'{action.capitalize()} a standalone {family} predictor.', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-e', '--protein-emb-dir', '--protein_emb_dir', type=Path, default=DATA / 'peptide_embeddings', help='Directory of peptide .npy embeddings')
    parser.add_argument('-g', '--genomic-emb-dir', '--genomic_emb_dir', type=Path, default=DATA / 'genome_embeddings', help='Directory of pathogen .npy embeddings')
    parser.add_argument('--prot-emb-size', '--prot_emb_size', type=positive_int, default=1280, help='Peptide feature dimension')
    parser.add_argument('--gen-emb-size', '--gen_emb_size', type=positive_int, default=512, help='Pathogen feature dimension')
    if action == 'train':
        parser.add_argument('-t', '--train', '--train_label_file', type=Path, default=DATA / 'csvs/supervision_edges/train.csv', help='Labeled training pairs')
        parser.add_argument('-v', '--validation', '--validation_label_file', type=Path, default=DATA / 'csvs/supervision_edges/validation.csv', help='Labeled validation pairs')
        parser.add_argument('-o', '--output-dir', '--output_dir', type=Path, default=ROOT / 'results' / family, help='Directory for trained weights, configuration, and metrics')
        parser.add_argument('--seed', type=int, default=123 if family == 'HLP' else 42, help='Training random seed')
    else:
        suffix = {'MLP': '.pth', 'HLP': '.pth', 'XGBoost': '.json', 'SVM': '.pkl'}[family]
        parser.add_argument('-w', '--weights', type=Path, default=DATA / 'weights' / (family + suffix), help='Model weight file')
        parser.add_argument('--config', type=Path, help='Training model_config.json (automatically read beside trained weights)')
        parser.add_argument('-t', '--input', '--test_label_file', '--query_edges', type=Path,
                            default=DATA / 'csvs/supervision_edges/test.csv' if action == 'test' else None,
                            required=action == 'predict', help='Pairs to score (labels required for testing)')
        parser.add_argument('-o', '--output', type=Path, default=ROOT / 'results' / family / f'{action}_predictions.csv', help='Output predictions CSV')
        parser.add_argument('--threshold', type=probability, default=0.5, help='Positive-class probability threshold')
    return parser


def read_config(args, family):
    path = args.config or args.weights.parent / 'model_config.json'
    if args.config or path.is_file():
        config = json.loads(path.read_text())
        if config.get('model') != family:
            raise ValueError(f'{path}: configuration is not for {family}')
        return config
    return None
