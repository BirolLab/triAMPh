"""Behavioral checks for portable standalone predictors and checkpoint round trips.

Run: python -m unittest discover -s tests -v
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.utils import (calculate_metrics, labels_from, load_features, read_pairs)

ROOT = Path(__file__).resolve().parents[1]


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.peptides = self.root / 'peptides'
        self.genomes = self.root / 'genomes'
        self.peptides.mkdir()
        self.genomes.mkdir()
        rng = np.random.default_rng(42)
        for name in ['A', 'B']:
            np.save(self.genomes / f'{name}.npy', rng.normal(size=(2, 3)))
        for split, names in [('train', ['001', '002', '003', '004', '005']),
                             ('validation', ['v1', 'v2', 'v3']), ('test', ['t1', 't2', 't3'])]:
            rows, context = [], []
            for index, name in enumerate(names):
                np.save(self.peptides / f'{name}.npy', rng.normal(size=(2, 4)))
                rows.append({'ID': name, 'Pathogens': 'A' if index % 2 == 0 else 'B',
                             'Sequences': 'TEST', 'Label': int(index % 2 == 0)})
                context.append({'ID': name, 'Pathogens': 'B' if index % 2 == 0 else 'A', 'Link': 'Positive'})
            pd.DataFrame(rows).to_csv(self.root / f'{split}.csv', index=False)
            pd.DataFrame(context).to_csv(self.root / f'{split}_context.csv', index=False)
        query = pd.read_csv(self.root / 'test.csv').iloc[[2, 0, 2, 1]].drop(columns=['Label'])
        query.to_csv(self.root / 'query.csv', index=False)
        self.data_args = ['--protein-emb-dir', str(self.peptides), '--genomic-emb-dir', str(self.genomes),
                          '--prot-emb-size', '4', '--gen-emb-size', '3']

    def tearDown(self):
        self.temp.cleanup()

    def test_identifiers_order_and_missing_embeddings(self):
        frame = read_pairs(self.root / 'train.csv', labeled=True)
        self.assertEqual(frame.ID.iloc[0], '001')
        frame = frame.iloc[[2, 0, 2]].reset_index(drop=True)
        features = load_features(frame, self.peptides, self.genomes, 4, 3)
        np.testing.assert_array_equal(features[0], features[2])
        self.assertEqual(features.shape, (3, 7))
        np.save(self.peptides / '001.npy', np.ones(4))
        np.testing.assert_array_equal(load_features(frame, self.peptides, self.genomes, 4, 3)[1, :4], np.ones(4))
        (self.peptides / '001.npy').unlink()
        with self.assertRaisesRegex(FileNotFoundError, '001.npy'):
            load_features(frame, self.peptides, self.genomes, 4, 3)

    def test_labels_and_single_class_metrics(self):
        with self.assertRaisesRegex(ValueError, 'Link'):
            labels_from(pd.DataFrame({'Link': ['Positive', 'typo']}))
        with self.assertRaisesRegex(ValueError, 'disagree'):
            labels_from(pd.DataFrame({'Link': ['Positive'], 'Label': [0]}))
        report = calculate_metrics([1, 1], [0.8, 0.2], ['A', 'B'])
        self.assertEqual(report['MacroF1'], 0.5)
        self.assertIsNone(report['AUROC'])
        json.dumps(report, allow_nan=False)

    def run_lifecycle(self, family):
        if family in ('MLP', 'HLP'):
            if importlib.util.find_spec('torch') is None:
                self.skipTest('torch is not installed')
            import torch
            torch.set_num_threads(1)
        if family == 'HLP' and importlib.util.find_spec('dgl') is None:
            self.skipTest('dgl is not installed')
        if family == 'XGBoost' and importlib.util.find_spec('xgboost') is None:
            self.skipTest('xgboost is not installed')
        if family in ('MLP', 'HLP'):
            main = __import__(f'src.{family}.cli', fromlist=['main']).main
        else:
            from src.classical import main as classical_main
            main = lambda action, argv: classical_main(family, action, argv)
        output = self.root / family
        train_args = self.data_args + ['--train', str(self.root / 'train.csv'), '--validation', str(self.root / 'validation.csv'), '--output-dir', str(output)]
        extras = []
        if family == 'MLP':
            train_args += ['--epochs', '2', '--batch-size', '4', '--device', 'cpu', '--divisor', '3']
        if family == 'XGBoost':
            train_args += ['--n-estimators', '3', '--max-depth', '2']
        if family == 'HLP':
            train_args += ['--epochs', '2', '--han-input-size', '8', '--han-hidden-size', '2', '--n-heads', '2', '--semantic-att-size', '4',
                           '--message-passing', str(self.root / 'train_context.csv'), '--validation-message-passing', str(self.root / 'validation_context.csv'), '--device', 'cpu']
            extras = ['--message-passing', str(self.root / 'test_context.csv'), '--device', 'cpu']
        suffix = {'MLP': '.pth', 'HLP': '.pth', 'SVM': '.pkl', 'XGBoost': '.json'}[family]
        with contextlib.redirect_stdout(io.StringIO()):
            main('train', train_args)
            self.assertTrue((output / (family + suffix)).is_file())
            self.assertTrue((output / 'model_config.json').is_file())
            # No dimensions or architecture are passed here: saved config must restore them.
            inference = ['--protein-emb-dir', str(self.peptides), '--genomic-emb-dir', str(self.genomes), '--weights', str(output / (family + suffix))] + extras
            main('test', inference + ['--input', str(self.root / 'test.csv'), '--output', str(output / 'test.csv')])
            main('predict', inference + ['--input', str(self.root / 'query.csv'), '--output', str(output / 'predictions.csv')])
        predicted = pd.read_csv(output / 'predictions.csv')
        expected = pd.read_csv(self.root / 'query.csv')
        self.assertEqual(list(predicted.ID), list(expected.ID))
        np.testing.assert_allclose(predicted['Prediction Score'].iloc[0], predicted['Prediction Score'].iloc[2])
        self.assertTrue(predicted['Prediction Score'].between(0, 1).all())
        self.assertTrue((output / 'test.metrics.json').is_file())
        if family in ('MLP', 'HLP'):
            history = pd.read_csv(output / 'validation_metrics.csv')
            config = json.loads((output / 'model_config.json').read_text())
            self.assertEqual(config['best_epoch'], int(history.loc[history.MacroF1.idxmax(), 'Epoch']))

    def test_mlp_round_trip_and_singleton_training_batch(self):
        self.run_lifecycle('MLP')

    def test_svm_round_trip(self):
        self.run_lifecycle('SVM')

    def test_xgboost_round_trip(self):
        self.run_lifecycle('XGBoost')

    def test_hlp_round_trip(self):
        self.run_lifecycle('HLP')

    def test_hlp_query_leakage_and_degenerate_graph(self):
        if importlib.util.find_spec('dgl') is None:
            self.skipTest('dgl is not installed')
        import torch
        from src.HLP.dataset import PairGraph
        from src.HLP.model import Projector, triAMPh
        from src.HLP.utils import META_PATHS
        torch.set_num_threads(1)
        query = read_pairs(self.root / 'train.csv', labeled=True).iloc[:1]
        with self.assertRaisesRegex(ValueError, 'overlap'):
            PairGraph(query, query, self.peptides, self.genomes, 4, 3)
        # A single peptide and pathogen, with no active message links, is valid.
        context = query.copy()
        context['Label'] = 0
        data = PairGraph(context, query, self.peptides, self.genomes, 4, 3)
        model = triAMPh(META_PATHS, 8, 2, 2, 0.5).eval()
        projector = Projector(4, 3, 8).eval()
        with torch.no_grad():
            p, g = projector(data.amp_embeddings, data.target_embeddings)
            scores = model.score_pairs(p, g, data.message_graph, data.query_graph, torch.device('cpu'))
        self.assertEqual(tuple(scores.shape), (1,))
        self.assertTrue(torch.isfinite(scores).all())

    def test_hlp_rejects_validation_links_in_training_context(self):
        if importlib.util.find_spec('dgl') is None:
            self.skipTest('dgl is not installed')
        from src.HLP.cli import main
        context = pd.concat([
            read_pairs(self.root / 'train_context.csv'),
            read_pairs(self.root / 'validation.csv').loc[lambda frame: frame.Label == 1, ['ID', 'Pathogens']].assign(Link='Positive'),
        ], ignore_index=True)
        context.to_csv(self.root / 'leaky_context.csv', index=False)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            main('train', self.data_args + [
                '--train', str(self.root / 'train.csv'), '--validation', str(self.root / 'validation.csv'),
                '--message-passing', str(self.root / 'leaky_context.csv'),
                '--validation-message-passing', str(self.root / 'validation_context.csv'),
                '--no-inductive', '--epochs', '1', '--device', 'cpu', '--output-dir', str(self.root / 'invalid'),
            ])

    def test_cli_help_outside_repository(self):
        for family in ('MLP', 'SVM', 'XGBoost', 'HLP'):
            for action in ('train', 'test', 'predict'):
                result = subprocess.run([sys.executable, str(ROOT / 'src' / family / f'{action}.py'), '--help'],
                                        cwd=self.root, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f'standalone {family}', result.stdout)


if __name__ == '__main__':
    unittest.main()
