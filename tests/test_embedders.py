"""Offline regression checks for standalone peptide embedding generation."""
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class EmbedderHelpTests(unittest.TestCase):
    def test_help_without_optional_dependencies_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ('ESM2_embedding_generation.py', 'NTv2_embedding_generation.py'):
                result = subprocess.run(
                    [sys.executable, '-S', str(ROOT / 'src/embedder' / name), '--help'],
                    cwd=directory, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('--output-dir', result.stdout)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'torch is not installed')
class ESM2EmbeddingTests(unittest.TestCase):
    def setUp(self):
        import torch
        from src.embedder import ESM2_embedding_generation

        self.torch = torch
        self.main = ESM2_embedding_generation.main
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'directory.with.dots'
        self.root.mkdir()
        self.fasta = self.root / 'peptides.fasta'
        self.fasta.write_text('>long label 001\nACDE\n>3178.0\nFG\n>short\nH\n')
        self.output = self.root / 'embeddings'

    def backend(self, records=None, batches=None):
        """A deterministic model makes special-token or row mix-ups visible."""
        torch = self.torch
        records = records if records is not None else [('long label 001', 'ACDE'), ('3178.0', 'FG'), ('short', 'H')]
        batches = batches if batches is not None else [[2], [1, 0]]
        calls = {'batching': [], 'converters': [], 'forward': []}

        class Dataset:
            sequence_labels = [label for label, _ in records]
            sequence_strs = [sequence for _, sequence in records]

            def __len__(self):
                return len(records)

            def __getitem__(self, index):
                return records[index]

            def get_batch_indices(self, toks_per_batch, extra_toks_per_seq=0):
                calls['batching'].append((toks_per_batch, extra_toks_per_seq))
                return batches

        class Alphabet:
            prepend_bos = True
            append_eos = True
            padding_idx = -103

            def get_batch_converter(self, truncation_seq_length=None):
                calls['converters'].append(truncation_seq_length)

                def convert(batch):
                    labels, sequences = zip(*batch)
                    clipped = [sequence[:truncation_seq_length] for sequence in sequences]
                    tokens = torch.full((len(batch), max(map(len, clipped)) + 2), -103, dtype=torch.long)
                    for index, sequence in enumerate(clipped):
                        tokens[index, 0] = -101
                        tokens[index, 1:len(sequence) + 1] = torch.tensor([ord(c) for c in sequence])
                        tokens[index, len(sequence) + 1] = -102
                    return list(labels), list(sequences), tokens

                return convert

        class Model:
            num_layers = 33
            embed_dim = 1280

            def __init__(self):
                self.training = True

            def eval(self):
                self.training = False
                return self

            def to(self, device):
                calls['device'] = str(device)
                return self

            def __call__(self, tokens, repr_layers, return_contacts=False):
                calls['forward'].append((tuple(repr_layers), return_contacts, self.training, torch.is_grad_enabled()))
                values = tokens.to(torch.float32).unsqueeze(-1) * 1000
                values = values + torch.arange(1280, dtype=torch.float32)
                return {'representations': {33: values}}

        esm = types.ModuleType('esm')
        esm.FastaBatchedDataset = types.SimpleNamespace(from_file=mock.Mock(return_value=Dataset()))
        esm.pretrained = types.SimpleNamespace(load_model_and_alphabet=mock.Mock(return_value=(Model(), Alphabet())))
        return esm, calls

    def invoke(self, args, esm=None):
        # Conversion must work even if fair-esm is not installed.
        with mock.patch.dict(sys.modules, {'esm': esm}), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return self.main(args)

    def generation_args(self, *extra):
        return ['--input', str(self.fasta), '--output-dir', str(self.output), '--device', 'cpu', *extra]

    def expected(self, sequence):
        return np.asarray([ord(c) * 1000 + np.arange(1280, dtype=np.float32) for c in sequence], dtype=np.float32)

    def test_fasta_outputs_preserve_residue_arrays_labels_and_batch_order(self):
        esm, calls = self.backend()
        self.invoke(self.generation_args(), esm)
        self.assertEqual(esm.pretrained.load_model_and_alphabet.call_args.args, ('esm2_t33_650M_UR50D',))
        self.assertEqual(calls['batching'], [(4096, 1)])
        self.assertEqual(calls['converters'], [1022])
        self.assertEqual(calls['device'], 'cpu')
        self.assertEqual(calls['forward'], [((33,), False, False, False)] * 2)
        self.assertEqual({p.name for p in self.output.iterdir()}, {'long label 001.npy', '3178.0.npy', 'short.npy'})
        for label, sequence in [('long label 001', 'ACDE'), ('3178.0', 'FG'), ('short', 'H')]:
            values = np.load(self.output / f'{label}.npy', allow_pickle=False)
            self.assertEqual(values.dtype, np.float32)
            np.testing.assert_array_equal(values, self.expected(sequence))

    def test_truncation_and_batch_controls_keep_only_real_residues(self):
        esm, calls = self.backend()
        self.invoke(self.generation_args('--toks-per-batch', '17', '--truncation-seq-length', '2'), esm)
        self.assertEqual(calls['batching'], [(17, 1)])
        self.assertEqual(calls['converters'], [2])
        np.testing.assert_array_equal(np.load(self.output / 'long label 001.npy'), self.expected('AC'))
        np.testing.assert_array_equal(np.load(self.output / 'short.npy'), self.expected('H'))

    def test_existing_files_require_explicit_overwrite_before_model_loading(self):
        self.output.mkdir()
        target = self.output / '3178.0.npy'
        np.save(target, np.array([123]))
        esm, _ = self.backend()
        with self.assertRaises((SystemExit, ValueError, FileExistsError)):
            self.invoke(self.generation_args(), esm)
        esm.pretrained.load_model_and_alphabet.assert_not_called()
        np.testing.assert_array_equal(np.load(target), [123])
        self.invoke(self.generation_args('--overwrite'), esm)
        np.testing.assert_array_equal(np.load(target), self.expected('FG'))

    def test_invalid_fasta_records_fail_before_model_loading(self):
        for records in ([], [('empty', '')], [('../escape', 'AC')], [('nested/name', 'AC')], [('nested\\name', 'AC')]):
            with self.subTest(records=records):
                esm, _ = self.backend(records, [])
                with self.assertRaises((SystemExit, ValueError)):
                    self.invoke(self.generation_args(), esm)
                esm.pretrained.load_model_and_alphabet.assert_not_called()
        esm, _ = self.backend()
        esm.FastaBatchedDataset.from_file.side_effect = AssertionError('Found duplicate sequence labels')
        with self.assertRaises((SystemExit, ValueError)):
            self.invoke(self.generation_args(), esm)
        esm.pretrained.load_model_and_alphabet.assert_not_called()

    def test_legacy_pt_conversion_is_exact_and_does_not_need_esm(self):
        source = self.root / 'existing.pt.files'
        source.mkdir()
        values = self.torch.arange(3 * 1280, dtype=self.torch.float32).reshape(3, 1280) / 7
        self.torch.save({'label': '3178.0', 'representations': {33: values}}, source / 'arbitrary_name.pt')
        (source / 'notes.txt').write_text('Ignore non-checkpoint inputs.')
        np.save(source / 'already_converted.npy', np.array([4]))
        self.invoke(['--input-dir', str(source), '--output-dir', str(self.output)])
        np.testing.assert_array_equal(np.load(self.output / '3178.0.npy'), values.numpy())
        self.assertEqual(list(self.output.glob('*.npy')), [self.output / '3178.0.npy'])

    def test_malformed_legacy_arrays_are_rejected(self):
        source = self.root / 'legacy'
        source.mkdir()
        for values in (self.torch.zeros(2, 1279), self.torch.empty(0, 1280), self.torch.full((2, 1280), float('nan'))):
            with self.subTest(shape=tuple(values.shape)):
                self.torch.save({'label': 'bad', 'representations': {33: values}}, source / 'bad.pt')
                with self.assertRaises((SystemExit, ValueError)):
                    self.invoke(['--input-dir', str(source), '--output-dir', str(self.output)])
                self.assertFalse((self.output / 'bad.npy').exists())


if __name__ == '__main__':
    unittest.main()
