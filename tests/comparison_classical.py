"""Compare original and cleaned-up classical inference on identical full test inputs.

Run from the repository root, with XGBoost installed:
    python tests/comparison_classical.py --old-source /path/to/legacy/XGBoost/test_XGBoost.py

The legacy source is an external input and is not included in this release.

The original experiment script requires historical paths/imports and evaluates an
entire sweep. This harness executes its original feature-preparation source and
predict_proba expressions for only the selected weights and the requested test CSV.
The one array-allocation adapter is explicit in the saved summaries: the supplied
genome directory contains 24 files, but the original script allocated 18 rows.
No mean-pooling, merge, feature-selection, or prediction formula is changed.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import platform
import shutil
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
import xgboost
from xgboost import XGBClassifier

import src.classical as current
from src.utils import load_features, read_pairs


def digest(path):
    hashed = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hashed.update(chunk)
    return hashed.hexdigest()


def macro_f1(labels, probabilities, pathogens):
    decisions = np.asarray(probabilities) >= 0.5
    pathogens = np.asarray(pathogens)
    values = [f1_score(np.asarray(labels)[pathogens == p], decisions[pathogens == p], zero_division=0)
              for p in sorted(set(pathogens))]
    return float(np.mean(values))


def keyed(frame):
    keys = frame[['ID', 'Pathogens']].copy()
    keys['ID'] = keys.ID.astype(str)
    keys['Pathogens'] = keys.Pathogens.astype(str)
    keys['Occurrence'] = keys.groupby(['ID', 'Pathogens'], sort=False).cumcount()
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-source', type=Path, required=True,
                        help='Pre-cleanup test_XGBoost.py containing the original feature-preparation block')
    parser.add_argument('--test', type=Path, default=ROOT / 'data/csvs/supervision_edges/test.csv')
    parser.add_argument('--peptide-embeddings', type=Path, default=ROOT / 'data/peptide_embeddings')
    parser.add_argument('--genome-embeddings', type=Path, default=ROOT / 'data/genome_embeddings')
    parser.add_argument('--weights', type=Path, default=ROOT / 'data/weights')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/implementation_comparison')
    args = parser.parse_args()
    for path in (args.old_source, args.test, args.weights / 'XGBoost.json', args.weights / 'SVM.pkl'):
        if not path.is_file():
            parser.error(f'Missing input file: {path}')
    for path in (args.peptide_embeddings, args.genome_embeddings):
        if not path.is_dir():
            parser.error(f'Missing embedding directory: {path}')
    threadpool_limits(limits=1)
    original_source = args.old_source.read_text()
    # Execute the literal old block; the unused datasets are empty because only
    # this test set is under comparison. This affects which unused peptide vectors
    # are loaded, not any test pair's vector or feature order.
    preparation = original_source[original_source.index('cnt = 0'):original_source.index('# ======================================== XGBoost')]
    genome_count = sum((args.genome_embeddings / name).is_file() for name in os.listdir(args.genome_embeddings))
    allocation_failure = None
    if genome_count > 18:
        try:
            np.empty((18, 512))[18] = np.zeros(512)
        except IndexError as error:
            allocation_failure = str(error)
    assert preparation.count('ntv2 = np.ndarray(shape=(18,512))') == 1
    adapted_preparation = preparation.replace('ntv2 = np.ndarray(shape=(18,512))', f'ntv2 = np.ndarray(shape=({genome_count},512))')
    test = pd.read_csv(args.test)
    scope = {
        'np': np, 'pd': pd, 'os': os,
        'test': test.copy(), 'training': test.iloc[:0].copy(),
        'val': test.iloc[:0].copy(), 'peptaid': test.iloc[:0].copy(),
        'p_emb_dir': str(args.peptide_embeddings), 'g_emb_dir': str(args.genome_embeddings),
    }
    print('Executing original feature-preparation block...', flush=True)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(adapted_preparation, str(args.old_source), 'exec'), scope)
    old_frame = scope['test']
    old_features = scope['t_data']
    old_labels = scope['t_labels']
    assert old_features.shape == (len(test), 1792), old_features.shape
    new_frame = read_pairs(args.test, labeled=True)
    new_features = load_features(new_frame, args.peptide_embeddings, args.genome_embeddings)
    alignment = keyed(old_frame).assign(old_row=np.arange(len(old_frame))).merge(
        keyed(new_frame).assign(new_row=np.arange(len(new_frame))),
        on=['ID', 'Pathogens', 'Occurrence'], how='outer', indicator=True, validate='one_to_one')
    assert (alignment['_merge'] == 'both').all()
    alignment = alignment.sort_values('new_row')
    old_index = alignment.old_row.to_numpy(dtype=int)
    new_index = alignment.new_row.to_numpy(dtype=int)
    assert len(old_frame) == len(new_frame) == len(test)
    np.testing.assert_array_equal(old_labels[old_index], new_frame.Label.to_numpy()[new_index])
    feature_diff = np.abs(old_features[old_index].astype(np.float64) - new_features[new_index].astype(np.float64))
    features_report = {
        'old_dtype': str(old_features.dtype), 'new_dtype': str(new_features.dtype),
        'old_shape': list(old_features.shape), 'new_shape': list(new_features.shape),
        'aligned_values_exactly_equal': bool(np.array_equal(old_features[old_index], new_features[new_index])),
        'max_absolute_difference': float(feature_diff.max()),
        'nonidentical_values': int(np.count_nonzero(feature_diff)),
    }
    print('Feature comparison:', features_report, flush=True)
    # Hash all files contributing test features. Both paths read these same files.
    inputs = []
    for column, folder in [('ID', args.peptide_embeddings), ('Pathogens', args.genome_embeddings)]:
        for name in sorted(new_frame[column].unique()):
            path = folder / (name + '.npy')
            inputs.append({'file': str(path), 'sha256': digest(path)})
    embedding_manifest_sha256 = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    run_metadata = {
        'test_csv': str(args.test), 'test_csv_sha256': digest(args.test),
        'rows': len(test), 'unique_pairs': len(test.drop_duplicates(['ID', 'Pathogens'])),
        'unique_peptides': int(new_frame.ID.nunique()), 'unique_pathogens': int(new_frame.Pathogens.nunique()),
        'old_source': str(args.old_source), 'old_source_sha256': digest(args.old_source),
        'new_sources_sha256': {str(path): digest(path) for path in [ROOT / 'src/classical.py', ROOT / 'src/utils.py']},
        'executed_original_block_sha256': hashlib.sha256(adapted_preparation.encode()).hexdigest(),
        'library_versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                             'sklearn': sklearn.__version__, 'xgboost': xgboost.__version__},
        'device': 'cpu', 'thread_limit': 1,
        'adaptations': [
            'Use current bundled test CSV, embedding directories, and selected checkpoint paths.',
            'Execute original test feature preparation and selected-model predict_proba rather than the original full sweep/other datasets.',
            'Unused training/validation/Peptaid tables are empty; their embeddings do not contribute to any test pair.',
            f'Change only genome-array row allocation from 18 to {genome_count}, because the supplied directory now includes six additional pathogens. All pooling and merging code remains literal original source.',
            'Capture the new implementation probabilities before CSV serialization; the actual new CLI main and save_predictions execute.',
        ],
        'old_unadapted_genome_allocation_failure': allocation_failure,
        'genome_files_in_directory': genome_count,
        'feature_comparison': features_report,
        'same_test_labels_after_key_alignment': True, 'pair_coverage_exact': True,
        'embedding_inputs_manifest_sha256': embedding_manifest_sha256,
    }
    for family, filename in [('XGBoost', 'XGBoost.json'), ('SVM', 'SVM.pkl')]:
        output = args.output / family
        output.mkdir(parents=True, exist_ok=True)
        reference_dir = output / 'reference_source'
        reference_dir.mkdir(exist_ok=True)
        for name in ['test_XGBoost.py', 'train_XGBoost.py']:
            reference_path = args.old_source.parent / name
            if reference_path.is_file() and reference_path.resolve() != (reference_dir / name).resolve():
                shutil.copy2(reference_path, reference_dir / name)
        checkpoint = args.weights / filename
        print('Computing original', family, 'on all', len(test), 'rows...', flush=True)
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter('always')
            if family == 'XGBoost':
                estimator = XGBClassifier()
                estimator.load_model(checkpoint)
                old_scores = estimator.predict_proba(old_features)[:, 1]
            else:
                with checkpoint.open('rb') as stream:
                    estimator = pickle.load(stream)
                old_scores = estimator.predict_proba(old_features)[:, 1]
            print('Original', family, 'complete; computing new implementation...', flush=True)
            capture = {}
            original_save = current.save_predictions

            def save_capture(frame, scores, *a, **kw):
                capture['frame'] = frame.copy()
                capture['scores'] = np.array(scores, copy=True)
                return original_save(frame, scores, *a, **kw)

            current.save_predictions = save_capture
            try:
                with contextlib.redirect_stdout(io.StringIO()) as log:
                    current.main(family, 'test', [
                        '--input', str(args.test), '--weights', str(checkpoint),
                        '--protein-emb-dir', str(args.peptide_embeddings), '--genomic-emb-dir', str(args.genome_embeddings),
                        '--output', str(output / 'new_predictions.csv')])
            finally:
                current.save_predictions = original_save
        new_scores = capture['scores']
        pd.testing.assert_frame_equal(capture['frame'], new_frame)
        new_probs = new_scores[new_index]
        old_probs = old_scores[old_index]
        differences = np.abs(new_probs.astype(np.float64) - old_probs.astype(np.float64))
        old_decisions, new_decisions = old_probs >= 0.5, new_probs >= 0.5
        labels = new_frame.Label.to_numpy()[new_index]
        pathogens = new_frame.Pathogens.to_numpy()[new_index]
        old_mf1 = macro_f1(labels, old_probs, pathogens)
        new_mf1 = macro_f1(labels, new_probs, pathogens)
        report = {
            **run_metadata, 'model': family, 'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
            'archived_old_sources': {str(path): digest(path) for path in sorted(reference_dir.glob('*.py'))},
            'threshold': 0.5, 'probability_absolute_tolerance': 1e-6,
            'exact_probability_matches': int(np.sum(old_probs == new_probs)),
            'exact_probabilities_equal': bool(np.array_equal(old_probs, new_probs)),
            'all_probabilities_within_tolerance': bool(np.all(differences <= 1e-6)),
            'max_absolute_probability_difference': float(differences.max()),
            'mean_absolute_probability_difference': float(differences.mean()),
            'class_disagreements': int(np.sum(old_decisions != new_decisions)),
            'old_macro_f1': old_mf1, 'new_macro_f1': new_mf1,
            'old_macro_f1_percent': 100 * old_mf1, 'new_macro_f1_percent': 100 * new_mf1,
            'macro_f1_difference': new_mf1 - old_mf1,
            'old_output_order_matches_new': bool(np.array_equal(old_index, new_index)),
            'warnings': sorted(set(str(item.message) for item in captured_warnings)),
        }
        original = old_frame[['ID', 'Pathogens']].copy()
        original['Label'] = old_labels
        original['Prediction Score'] = old_scores
        original['Prediction'] = (old_scores >= 0.5).astype(int)
        original.to_csv(output / 'old_predictions.csv', index=False)
        np.save(output / 'old_probabilities.npy', old_scores)
        np.save(output / 'new_probabilities.npy', new_scores)
        aligned = alignment[['ID', 'Pathogens', 'Occurrence', 'old_row', 'new_row']].copy()
        aligned['Label'] = labels
        aligned['OldProbability'] = old_probs
        aligned['NewProbability'] = new_probs
        aligned['AbsoluteDifference'] = differences
        aligned['OldPrediction'] = old_decisions.astype(int)
        aligned['NewPrediction'] = new_decisions.astype(int)
        aligned.to_csv(output / 'pair_comparison.csv', index=False)
        per_pathogen = []
        for pathogen in sorted(set(pathogens)):
            mask = pathogens == pathogen
            per_pathogen.append({'Pathogens': pathogen, 'Rows': int(mask.sum()),
                                 'OldF1': float(f1_score(labels[mask], old_decisions[mask], zero_division=0)),
                                 'NewF1': float(f1_score(labels[mask], new_decisions[mask], zero_division=0)),
                                 'ClassDisagreements': int(np.sum(old_decisions[mask] != new_decisions[mask]))})
        pd.DataFrame(per_pathogen).to_csv(output / 'per_pathogen_comparison.csv', index=False)
        (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        (output / 'embedding_inputs.json').write_text(json.dumps(inputs, indent=2) + '\n')
        (output / 'new_cli.log').write_text(log.getvalue())
        print(f'{family}: exact={report["exact_probabilities_equal"]}, maxdiff={report["max_absolute_probability_difference"]}, disagreements={report["class_disagreements"]}, old/new MacroF1={old_mf1}/{new_mf1}', flush=True)


if __name__ == '__main__':
    main()
