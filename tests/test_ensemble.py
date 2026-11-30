"""Behavioral tests for the fixed XGBoost + MLP + HLP stacking interface."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
BASE_COLUMNS = ['XGBoost Score', 'MLP Score', 'HLP Score']


class EnsembleCliTests(unittest.TestCase):
    def test_help_from_outside_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            for action in ('train', 'test', 'predict'):
                result = subprocess.run(
                    [sys.executable, str(ROOT / 'src/ensemble' / f'{action}.py'), '--help'],
                    cwd=directory, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--message-passing', result.stdout)
                if action != 'train':
                    self.assertIn('--metalearner', result.stdout)


class EnsembleWorkflowTests(unittest.TestCase):
    """Train small independent bases once, then exercise the public ensemble CLI."""

    @classmethod
    def setUpClass(cls):
        for name in ('torch', 'dgl', 'xgboost'):
            if importlib.util.find_spec(name) is None:
                raise unittest.SkipTest(f'{name} is not installed')
        import torch
        from src.MLP.cli import main as mlp_main
        from src.HLP.cli import main as hlp_main
        from src.classical import main as classical_main
        from src.ensemble.cli import main as ensemble_main

        torch.set_num_threads(1)
        cls.main = staticmethod(ensemble_main)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.peptides = cls.root / 'peptides'
        cls.genomes = cls.root / 'genomes'
        cls.peptides.mkdir()
        cls.genomes.mkdir()
        rng = np.random.default_rng(42)
        for name in ('A', 'B'):
            np.save(cls.genomes / f'{name}.npy', rng.normal(size=(2, 3)).astype(np.float32))
        splits = {
            'base_train': ['001', '002', '003', '004', '005'],
            'base_validation': ['v1', 'v2', 'v3', 'v4'],
            'calibration': ['c1', 'c2', 'c3', 'c4', 'c5', 'c6'],
            'test': ['t1', 't2', 't3', 't4'],
        }
        for split, identifiers in splits.items():
            pairs, context = [], []
            for index, identifier in enumerate(identifiers):
                np.save(cls.peptides / f'{identifier}.npy', rng.normal(size=(2, 4)).astype(np.float32))
                pairs.append({
                    'ID': identifier, 'Pathogens': 'A' if index % 2 == 0 else 'B',
                    'Label': int(index % 2 == 0), 'Sequences': 'TEST',
                })
                context.append({
                    'ID': identifier, 'Pathogens': 'B' if index % 2 == 0 else 'A',
                    'Link': 'Positive',
                })
            pd.DataFrame(pairs).to_csv(cls.root / f'{split}.csv', index=False)
            pd.DataFrame(context).to_csv(cls.root / f'{split}_context.csv', index=False)
        queries = pd.read_csv(cls.root / 'test.csv').iloc[[2, 0, 2, 3, 1]].drop(columns='Label')
        queries.to_csv(cls.root / 'queries.csv', index=False)
        cls.base_root = cls.root / 'base_models'
        cls.ensemble_root = cls.root / 'ensemble'
        data_args = [
            '--protein-emb-dir', str(cls.peptides), '--genomic-emb-dir', str(cls.genomes),
            '--prot-emb-size', '4', '--gen-emb-size', '3',
        ]
        common = data_args + [
            '--train', str(cls.root / 'base_train.csv'),
            '--validation', str(cls.root / 'base_validation.csv'),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            classical_main('XGBoost', 'train', common + [
                '--n-estimators', '4', '--max-depth', '2',
                '--output-dir', str(cls.base_root / 'XGBoost'),
            ])
            mlp_main('train', common + [
                '--epochs', '2', '--batch-size', '4', '--divisor', '3', '--device', 'cpu',
                '--output-dir', str(cls.base_root / 'MLP'),
            ])
            hlp_main('train', common + [
                '--epochs', '2', '--han-input-size', '8', '--han-hidden-size', '2',
                '--n-heads', '2', '--semantic-att-size', '4', '--device', 'cpu',
                '--message-passing', str(cls.root / 'base_train_context.csv'),
                '--validation-message-passing', str(cls.root / 'base_validation_context.csv'),
                '--output-dir', str(cls.base_root / 'HLP'),
            ])
        cls.weight_paths = {
            '--xgboost-weights': cls.base_root / 'XGBoost/XGBoost.json',
            '--mlp-weights': cls.base_root / 'MLP/MLP.pth',
            '--hlp-weights': cls.base_root / 'HLP/HLP.pth',
            '--projector-weights': cls.base_root / 'HLP/HLP_projection_matrices.pth',
        }
        cls.initial_weight_hashes = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in cls.weight_paths.values()
        }
        cls.embedding_args = [
            '--protein-emb-dir', str(cls.peptides), '--genomic-emb-dir', str(cls.genomes),
            '--device', 'cpu', '--batch-size', '4',
        ]
        cls.base_args = [value for pair in cls.weight_paths.items() for value in (pair[0], str(pair[1]))]
        with contextlib.redirect_stdout(io.StringIO()):
            ensemble_main('train', cls.embedding_args + cls.base_args + [
                '--train', str(cls.root / 'calibration.csv'),
                '--message-passing', str(cls.root / 'calibration_context.csv'),
                '--validation', str(cls.root / 'test.csv'),
                '--validation-message-passing', str(cls.root / 'test_context.csv'),
                '--output-dir', str(cls.ensemble_root),
            ])
            # Independent standalone predictions ensure the ensemble labels its
            # three input columns correctly, not merely consistently with itself.
            plain_embedding_args = cls.embedding_args[:4]
            expected_dir = cls.root / 'standalone_predictions'
            expected_dir.mkdir()
            query_args = plain_embedding_args + ['--input', str(cls.root / 'queries.csv')]
            classical_main('XGBoost', 'predict', query_args + [
                '--weights', str(cls.weight_paths['--xgboost-weights']),
                '--output', str(expected_dir / 'XGBoost.csv'),
            ])
            mlp_main('predict', query_args + [
                '--weights', str(cls.weight_paths['--mlp-weights']),
                '--device', 'cpu', '--batch-size', '4',
                '--output', str(expected_dir / 'MLP.csv'),
            ])
            hlp_main('predict', query_args + [
                '--weights', str(cls.weight_paths['--hlp-weights']),
                '--projector-weights', str(cls.weight_paths['--projector-weights']),
                '--message-passing', str(cls.root / 'test_context.csv'), '--device', 'cpu',
                '--output', str(expected_dir / 'HLP.csv'),
            ])
        cls.expected_base_scores = {
            f'{name} Score': pd.read_csv(expected_dir / f'{name}.csv')['Prediction Score'].to_numpy()
            for name in ('XGBoost', 'MLP', 'HLP')
        }

    def setUp(self):
        self.output_temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.output_temp.cleanup)
        self.output = Path(self.output_temp.name)

    def inference_args(self):
        return self.embedding_args + [
            '--metalearner', str(self.ensemble_root / 'metalearner.pickle'),
            '--message-passing', str(self.root / 'test_context.csv'),
        ]

    def run_quiet(self, action, args):
        with contextlib.redirect_stdout(io.StringIO()):
            self.main(action, args)

    def test_training_saves_only_meta_learner_and_honors_validation(self):
        self.assertTrue((self.ensemble_root / 'metalearner.pickle').is_file())
        self.assertTrue((self.ensemble_root / 'ensemble_config.json').is_file())
        self.assertTrue((self.ensemble_root / 'train_predictions.csv').is_file())
        self.assertTrue((self.ensemble_root / 'train_predictions.metrics.json').is_file())
        self.assertTrue((self.ensemble_root / 'validation_predictions.csv').is_file())
        self.assertTrue((self.ensemble_root / 'validation_predictions.metrics.json').is_file())
        for filename, expected in self.initial_weight_hashes.items():
            self.assertEqual(hashlib.sha256(Path(filename).read_bytes()).hexdigest(), expected)
        with (self.ensemble_root / 'metalearner.pickle').open('rb') as stream:
            model = pickle.load(stream)
        self.assertEqual(model.n_features_in_, 3)
        np.testing.assert_array_equal(model.classes_, [0, 1])

    def test_reload_preserves_feature_order_pair_order_duplicates_and_threshold(self):
        from src.ensemble.model import FEATURE_ORDER
        self.assertEqual(tuple(FEATURE_ORDER), ('xgboost', 'mlp', 'hlp'))
        output = self.output / 'predictions.csv'
        self.run_quiet('predict', self.inference_args() + [
            '--input', str(self.root / 'queries.csv'), '--output', str(output),
        ])
        predicted = pd.read_csv(output)
        queries = pd.read_csv(self.root / 'queries.csv')
        self.assertEqual(predicted[['ID', 'Pathogens']].to_dict('records'), queries[['ID', 'Pathogens']].to_dict('records'))
        self.assertEqual(predicted.Sequences.tolist(), queries.Sequences.tolist())
        self.assertEqual(predicted['Prediction Score'].iloc[0], predicted['Prediction Score'].iloc[2])
        for column, expected_scores in self.expected_base_scores.items():
            np.testing.assert_allclose(predicted[column], expected_scores, rtol=0, atol=1e-7)
        with (self.ensemble_root / 'metalearner.pickle').open('rb') as stream:
            learner = pickle.load(stream)
        expected = learner.predict_proba(predicted[BASE_COLUMNS].to_numpy())[:, 1]
        np.testing.assert_allclose(predicted['Prediction Score'], expected, rtol=1e-7, atol=1e-9)
        np.testing.assert_array_equal(predicted.Prediction, expected >= 0.5)
        zero_output = self.output / 'threshold_zero.csv'
        self.run_quiet('predict', self.inference_args() + [
            '--input', str(self.root / 'queries.csv'), '--output', str(zero_output), '--threshold', '0',
        ])
        zero = pd.read_csv(zero_output)
        np.testing.assert_array_equal(zero.Prediction, np.ones(len(zero), dtype=int))
        np.testing.assert_allclose(zero['Prediction Score'], predicted['Prediction Score'], rtol=0, atol=0)

    def test_labeled_testing_and_unlabeled_prediction(self):
        output = self.output / 'test.csv'
        self.run_quiet('test', self.inference_args() + [
            '--input', str(self.root / 'test.csv'), '--output', str(output),
        ])
        self.assertTrue(output.with_suffix('.metrics.json').is_file())
        metrics = json.loads(output.with_suffix('.metrics.json').read_text())
        self.assertIn('MacroF1', metrics)
        with self.assertRaisesRegex(ValueError, 'Label|Link|label'):
            self.run_quiet('test', self.inference_args() + [
                '--input', str(self.root / 'queries.csv'), '--output', str(self.output / 'invalid.csv'),
            ])

    def test_invalid_meta_learner_feature_count_and_classes(self):
        rng = np.random.default_rng(9)
        for dimensions, classes in [(2, [0, 1]), (3, [1, 2])]:
            with self.subTest(dimensions=dimensions, classes=classes):
                model = LogisticRegression().fit(rng.normal(size=(8, dimensions)), classes * 4)
                weights = self.output / f'invalid_{dimensions}_{classes[0]}.pickle'
                with weights.open('wb') as stream:
                    pickle.dump(model, stream)
                with self.assertRaises(ValueError):
                    self.run_quiet('predict', self.embedding_args + self.base_args + [
                        '--input', str(self.root / 'queries.csv'),
                        '--message-passing', str(self.root / 'test_context.csv'),
                        '--metalearner', str(weights), '--output', str(self.output / 'invalid.csv'),
                    ])

    def test_rejects_overlapping_meta_train_and_validation_pairs(self):
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.run_quiet('train', self.embedding_args + self.base_args + [
                '--train', str(self.root / 'calibration.csv'),
                '--message-passing', str(self.root / 'calibration_context.csv'),
                '--validation', str(self.root / 'calibration.csv'),
                '--validation-message-passing', str(self.root / 'calibration_context.csv'),
                '--output-dir', str(self.output / 'invalid_training'),
            ])

    def test_saved_bundle_remains_loadable_after_moving_its_directory(self):
        bundle = self.output / 'moved_bundle'
        shutil.copytree(self.root, bundle)
        hidden = self.root / 'temporarily_hidden_base_models'
        self.base_root.rename(hidden)
        try:
            self.run_quiet('predict', [
                '--protein-emb-dir', str(bundle / 'peptides'),
                '--genomic-emb-dir', str(bundle / 'genomes'), '--device', 'cpu',
                '--metalearner', str(bundle / 'ensemble/metalearner.pickle'),
                '--message-passing', str(bundle / 'test_context.csv'),
                '--input', str(bundle / 'queries.csv'), '--output', str(bundle / 'moved_predictions.csv'),
            ])
            self.assertEqual(len(pd.read_csv(bundle / 'moved_predictions.csv')), 5)
        finally:
            hidden.rename(self.base_root)


if __name__ == '__main__':
    unittest.main()
