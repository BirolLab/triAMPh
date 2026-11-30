"""Compare pre-cleanup and current MLP inference on the complete bundled test split.

Run from the repository root, supplying an archived pre-cleanup MLP directory:
    python tests/comparison_mlp.py --legacy-dir /path/to/legacy/MLP

The legacy source is an external input and is not included in this release.
The historical dataset and model are imported unchanged from that directory. The old
inference loop is reproduced from MLP/test.py because that entry point prints
metrics instead of returning predictions and its CLI lacks the argparse import.
Only module loading, explicit input paths, CPU selection, and result capture are
adapted. Batch size 32, pooling, dtype, model architecture,
checkpoint loading, sigmoid and threshold match the old implementation.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def macro_f1(frame, column):
    return float(np.mean([
        f1_score(group.Label.to_numpy(), (group[column].to_numpy() >= .5).astype(int), zero_division=0)
        for _, group in frame.groupby('Pathogens', sort=True)
    ]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-dir', type=Path, required=True,
                        help='Pre-cleanup MLP source directory containing model.py, dataset.py, and test.py')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/implementation_comparison/MLP')
    args = parser.parse_args()
    OLD, OUTPUT = args.legacy_dir, args.output
    for name in ('model.py', 'dataset.py', 'test.py'):
        if not (OLD / name).is_file():
            parser.error(f'Missing legacy source file: {OLD / name}')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive = OUTPUT / 'reference_source'
    archive.mkdir(exist_ok=True)
    for name in ('model.py', 'dataset.py', 'test.py'):
        if (OLD / name).resolve() != (archive / name).resolve():
            shutil.copy2(OLD / name, archive / name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    test_path = ROOT / 'data/csvs/supervision_edges/test.csv'
    weights = ROOT / 'data/weights/MLP.pth'
    peptide_dir = ROOT / 'data/peptide_embeddings'
    genome_dir = ROOT / 'data/genome_embeddings'
    test = pd.read_csv(test_path, dtype={'ID': str, 'Pathogens': str})
    old_model_module = load_module('comparison_old_mlp_model', OLD / 'model.py')
    old_dataset_module = load_module('comparison_old_mlp_dataset', OLD / 'dataset.py')
    model = old_model_module.triAMPh_MLP(1792, torch.nn.ReLU(), 2)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval()
    dataset = old_dataset_module.MLPDataset(str(test_path), str(peptide_dir), str(genome_dir))
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)
    old_logits, old_labels, old_pathogens = [], [], []
    started = time.monotonic()
    with torch.no_grad():
        for ps, gs, labels, pathogens in loader:
            old_logits.append(model(ps, gs).cpu())
            old_labels.append(labels)
            old_pathogens.extend(pathogens)
    old_scores = torch.sigmoid(torch.cat(old_logits)).numpy()
    old_labels = torch.cat(old_labels).numpy()
    assert len(test) == len(old_scores)
    assert list(test.Pathogens) == list(old_pathogens)
    assert np.array_equal((test.Link == 'Positive').astype(int), old_labels)
    old_frame = test[['ID', 'Pathogens']].copy()
    old_frame['Label'] = old_labels
    old_frame['Prediction Score'] = old_scores
    old_frame['Prediction'] = (old_scores >= .5).astype(int)
    old_frame.to_csv(OUTPUT / 'old_predictions.csv', index=False)
    old_seconds = time.monotonic() - started
    print(f'Old MLP evaluated {len(test)} pairs in {old_seconds:.3f}s', flush=True)

    from src.MLP import cli
    original_writer = cli.save_predictions
    captured = {}
    def capture(frame, scores, *args, **kwargs):
        captured['frame'] = frame.copy()
        captured['scores'] = scores.copy()
        return original_writer(frame, scores, *args, **kwargs)
    cli.save_predictions = capture
    started = time.monotonic()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as log:
            cli.main('test', ['--input', str(test_path), '--weights', str(weights),
                             '--protein-emb-dir', str(peptide_dir), '--genomic-emb-dir', str(genome_dir),
                             '--device', 'cpu', '--batch-size', '32', '--divisor', '2',
                             '--output', str(OUTPUT / 'new_predictions.csv')])
        (OUTPUT / 'new_cli.log').write_text(log.getvalue())
    finally:
        cli.save_predictions = original_writer
    new_seconds = time.monotonic() - started
    print(f'New MLP evaluated {len(captured["frame"])} pairs in {new_seconds:.3f}s', flush=True)
    new_frame = captured['frame'][['ID', 'Pathogens', 'Label']].copy()
    new_frame['Prediction Score'] = captured['scores']
    for frame in (old_frame, new_frame):
        frame['Occurrence'] = frame.groupby(['ID', 'Pathogens'], sort=False).cumcount()
    comparison = old_frame.rename(columns={'Prediction Score': 'Old Score', 'Label': 'Old Label', 'Prediction': 'Old Prediction'}).merge(
        new_frame.rename(columns={'Prediction Score': 'New Score', 'Label': 'New Label'}),
        on=['ID', 'Pathogens', 'Occurrence'], how='outer', validate='one_to_one', indicator=True)
    assert comparison._merge.eq('both').all(), 'Pair coverage differs'
    assert comparison['Old Label'].equals(comparison['New Label']), 'Labels differ'
    comparison['Label'] = comparison.pop('Old Label')
    comparison.drop(columns=['New Label', '_merge'], inplace=True)
    comparison['New Prediction'] = (comparison['New Score'] >= .5).astype(int)
    comparison['Absolute Difference'] = np.abs(comparison['Old Score'].astype(np.float64) - comparison['New Score'].astype(np.float64))
    comparison['Class Changed'] = comparison['Old Prediction'] != comparison['New Prediction']
    comparison.to_csv(OUTPUT / 'pair_comparison.csv', index=False, float_format='%.17g')
    old_macro, new_macro = macro_f1(comparison, 'Old Score'), macro_f1(comparison, 'New Score')

    sources = [OLD / name for name in ['model.py', 'dataset.py', 'test.py']]
    sources += [ROOT / name for name in ['src/MLP/model.py', 'src/MLP/cli.py', 'src/utils.py']]
    # Hash exactly the embedding files used by both runs, and a canonical inventory.
    inventory = []
    for column, folder in [('ID', peptide_dir), ('Pathogens', genome_dir)]:
        for identifier in sorted(test[column].unique()):
            path = folder / f'{identifier}.npy'
            inventory.append({'file': str(path.relative_to(ROOT)), 'sha256': digest(path), 'bytes': path.stat().st_size})
    (OUTPUT / 'embedding_inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    summary = {
        'model': 'MLP', 'test_pairs': len(test), 'old_output_pairs': len(old_frame), 'new_output_pairs': len(new_frame),
        'unique_pairs': int(test.drop_duplicates(['ID', 'Pathogens']).shape[0]),
        'pathogens': int(test.Pathogens.nunique()),
        'pair_coverage_identical': True, 'labels_identical': True,
        'probabilities_bitwise_identical': bool(np.array_equal(comparison['Old Score'], comparison['New Score'])),
        'max_absolute_probability_difference': float(comparison['Absolute Difference'].max()),
        'mean_absolute_probability_difference': float(comparison['Absolute Difference'].mean()),
        'probabilities_equal_at_absolute_tolerance_1e_6': bool(np.allclose(comparison['Old Score'], comparison['New Score'], rtol=0, atol=1e-6)),
        'class_disagreements_at_threshold_0_5': int(comparison['Class Changed'].sum()),
        'old_macro_f1': old_macro, 'new_macro_f1': new_macro, 'macro_f1_difference': new_macro - old_macro,
        'old_seconds': old_seconds, 'new_seconds': new_seconds,
        'settings': {'device': 'cpu', 'torch_threads': 1, 'batch_size': 32, 'divisor': 2, 'peptide_dim': 1280, 'genome_dim': 512},
        'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__},
        'inputs': {'test_csv': str(test_path), 'test_csv_sha256': digest(test_path), 'checkpoint': str(weights), 'checkpoint_sha256': digest(weights),
                   'embedding_inventory_sha256': digest(OUTPUT / 'embedding_inventory.json')},
        'source_sha256': {str(path): digest(path) for path in sources},
        'adapters': [
            'Historical model.py and dataset.py imported unchanged by file path to avoid broken old package/CLI imports.',
            'Historical test_MLP forward loop reproduced with batch_size=32, shuffle=False, and pin_memory=True; explicit CPU and selected input/checkpoint paths. num_workers=0 instead of 4 because worker socket sharing is forbidden here; samples and batch boundaries remain identical.',
            'Historical function only printed metrics, so probabilities and labels were captured by the harness using the same forward and sigmoid operations.',
            'New actual CLI main(test) invoked; its output writer additionally captured raw float32 probabilities before CSV serialization.',
            'Comparisons align ID, Pathogens, and occurrence index; MacroF1 independently calculated with sklearn on each pathogen then averaged.',
        ],
        'limitations': ['Same-checkpoint inference equivalence only; this does not compare training trajectories or GPUs.'],
    }
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
