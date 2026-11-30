"""Generate triAMPh peptide embeddings directly from FASTA using ESM2 layer 33.

Extraction follows Meta's fair-esm scripts/extract.py (MIT licensed):
https://github.com/facebookresearch/esm/blob/main/scripts/extract.py
"""
import argparse
from pathlib import Path
import warnings

MODEL_NAME = 'esm2_t33_650M_UR50D'
LAYER = 33
FEATURES = 1280
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / 'data/peptide_embeddings'


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


def get_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('-i', '--input', '--fasta', type=Path,
                        help='Peptide FASTA; each complete header becomes the output filename')
    inputs.add_argument('--input-dir', '--input_dir', type=Path,
                        help='Optional conversion mode: existing extract.py per-token .pt files')
    parser.add_argument('-o', '--output-dir', '--output_dir', type=Path,
                        help='Output .npy directory; defaults to data/peptide_embeddings for FASTA, or the input directory for .pt conversion')
    parser.add_argument('--device', default='auto', help='auto, cpu, or a PyTorch device such as cuda:0')
    parser.add_argument('--nogpu', action='store_true', help='Use CPU (alias for --device cpu)')
    parser.add_argument('--toks-per-batch', '--toks_per_batch', type=positive_int, default=4096,
                        help='Token budget used by the original ESM extraction script')
    parser.add_argument('--truncation-seq-length', '--truncation_seq_length', type=positive_int, default=1022,
                        help='Extract at most this many residues per sequence, matching extract.py')
    parser.add_argument('--cache-dir', type=Path,
                        help='Optional torch hub directory; model files are cached in its checkpoints/ subdirectory')
    parser.add_argument('--overwrite', action='store_true', help='Replace existing .npy outputs')
    return parser


def output_path(directory, label):
    if (not isinstance(label, str) or not label or label in ('.', '..')
            or '/' in label or '\\' in label or '\x00' in label):
        raise ValueError(f'FASTA labels must be nonempty filenames without path separators: {label!r}')
    return directory / f'{label}.npy'


def check_outputs(directory, labels, overwrite):
    if len(set(labels)) != len(labels):
        raise ValueError('Found duplicate sequence labels')
    for label in labels:
        path = output_path(directory, label)
        if path.exists() and not overwrite:
            raise FileExistsError(f'Output already exists: {path}; use --overwrite to replace it')


def save_embedding(path, representation):
    import numpy as np

    array = representation.detach().cpu().numpy()
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != FEATURES:
        raise ValueError(f'{path.name}: expected a nonempty per-residue array with {FEATURES} features, got {array.shape}')
    if not np.isfinite(array).all():
        raise ValueError(f'{path.name}: embedding contains nonfinite values')
    np.save(path, array, allow_pickle=False)


def generate(args):
    import torch
    try:
        from esm import FastaBatchedDataset, pretrained
    except ImportError as error:
        raise ValueError('FASTA generation requires fair-esm: python -m pip install fair-esm==2.0.0') from error

    if not args.input.is_file():
        raise FileNotFoundError(f'FASTA file does not exist: {args.input}')
    try:
        dataset = FastaBatchedDataset.from_file(args.input)
    except AssertionError as error:
        raise ValueError(str(error)) from error
    if not len(dataset):
        raise ValueError(f'No FASTA records found in {args.input}')
    labels, sequences = zip(*(dataset[index] for index in range(len(dataset))))
    if any(not sequence for sequence in sequences):
        raise ValueError('Every FASTA record must contain a peptide sequence')
    output_dir = args.output_dir or DEFAULT_OUTPUT
    check_outputs(output_dir, labels, args.overwrite)
    truncated = sum(len(sequence) > args.truncation_seq_length for sequence in sequences)
    if truncated:
        warnings.warn(f'{truncated} sequences exceed {args.truncation_seq_length} residues and will be truncated, matching extract.py.', stacklevel=2)
    if args.nogpu and args.device not in ('auto', 'cpu'):
        raise ValueError('--nogpu cannot be combined with a non-CPU --device')
    device_name = 'cpu' if args.nogpu else args.device
    if device_name == 'auto':
        device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; use --device cpu')

    print(f'Loading {MODEL_NAME}; the first run downloads its checkpoint if uncached.', flush=True)
    previous_cache = torch.hub.get_dir()
    try:
        if args.cache_dir:
            torch.hub.set_dir(str(args.cache_dir))
        model, alphabet = pretrained.load_model_and_alphabet(MODEL_NAME)
    finally:
        if args.cache_dir:
            torch.hub.set_dir(previous_cache)
    model = model.to(device)
    model.eval()
    # Keep the reference batching and token slicing so .npy values match the
    # original extract.py --include per_tok --repr_layers 33 plus conversion.
    batches = dataset.get_batch_indices(args.toks_per_batch, extra_toks_per_seq=1)
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=batches,
        collate_fn=alphabet.get_batch_converter(args.truncation_seq_length))
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Generating {len(dataset)} peptide embeddings with {MODEL_NAME} on {device}.', flush=True)
    with torch.no_grad():
        for batch_number, (batch_labels, batch_sequences, tokens) in enumerate(loader, start=1):
            result = model(tokens.to(device), repr_layers=[LAYER], return_contacts=False)
            representations = result['representations'][LAYER].cpu()
            for index, (label, sequence) in enumerate(zip(batch_labels, batch_sequences)):
                length = min(args.truncation_seq_length, len(sequence))
                # Exclude BOS, EOS, and padding; pooling remains in the predictors.
                save_embedding(output_path(output_dir, label), representations[index, 1:length + 1])
            print(f'Batch {batch_number}/{len(batches)} saved.', flush=True)
    print(f'Embeddings saved to {output_dir}', flush=True)


def convert(args):
    import torch

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f'Input directory does not exist: {args.input_dir}')
    files = sorted(path for path in args.input_dir.iterdir()
                   if path.is_file() and path.suffix.lower() == '.pt')
    if not files:
        raise ValueError(f'No .pt files found in {args.input_dir}')
    output_dir = args.output_dir or args.input_dir
    labels = set()
    for path in files:
        data = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(data, dict) or 'label' not in data or LAYER not in data.get('representations', {}):
            raise ValueError(f'{path}: expected label and per-token representations[{LAYER}] from extract.py')
        label = data['label']
        check_outputs(output_dir, [label], args.overwrite)
        if label in labels:
            raise ValueError(f'Duplicate peptide label in .pt files: {label!r}')
        labels.add(label)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_embedding(output_path(output_dir, label), data['representations'][LAYER])
    print(f'Converted {len(files)} peptide embeddings to {output_dir}', flush=True)


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    try:
        if args.input is not None:
            generate(args)
        else:
            convert(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
