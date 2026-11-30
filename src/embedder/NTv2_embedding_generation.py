"""Generate NTv2 genome embeddings from FASTA assemblies.

The command uses the 50M NTv2 model and layer 12, matching the released triAMPh
predictors. One output array contains a mean-pooled vector per genome window;
the predictors average these window vectors when loading the embedding.
"""
import argparse
from pathlib import Path
import re


MODEL_NAME = '50M_multi_species_v2'
REPRESENTATION_LAYER = 12
FASTA_SUFFIXES = {'.fasta', '.fa', '.fna', '.fas'}


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return value


class GenomicEmbeddingGenerator:
    """Generate the genome representation expected by the selected weights."""

    def __init__(self):
        from nucleotide_transformer.pretrained import get_pretrained_model
        import haiku as hk

        self.parameters, forward_fn, self.tokenizer, self.config = get_pretrained_model(
            model_name=MODEL_NAME,
            embeddings_layers_to_save=(REPRESENTATION_LAYER,),
            max_positions=1000,
        )
        self.forward_fn = hk.transform(forward_fn)

    def _tokenize_windows(self, sequence):
        """Retain the window boundaries used to create the supplied embeddings."""
        token_ids = []
        start, end = 0, 10000
        while start < len(sequence):
            end = min(end, len(sequence))
            last_error = None
            while end > start:
                try:
                    encoded = self.tokenizer.batch_tokenize([sequence[start:end]])
                    break
                except Exception as error:
                    last_error = error
                    end -= 1
            else:
                raise ValueError(
                    f'Unable to tokenize genome sequence at nucleotide offset {start}'
                ) from last_error
            # batch_tokenize returns (token strings, token IDs) for each input.
            token_ids.append(encoded[0][1])
            start = end
            end += 6000
        return token_ids

    def embed_based_on_token(self, file_path, batch_size=4, output_path=None):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from Bio.SeqIO.FastaIO import SimpleFastaParser

        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        file_path = Path(file_path)
        output_path = Path(output_path) if output_path is not None else file_path.with_suffix('.npy')
        with file_path.open() as handle:
            # Contigs are concatenated, as in the original embedding workflow.
            sequence = ''.join(re.sub(r'[^ACTGN]', 'N', seq.upper())
                               for _, seq in SimpleFastaParser(handle))
        if not sequence:
            raise ValueError(f'No nucleotide sequence found in FASTA file: {file_path}')
        tokens = jnp.asarray(self._tokenize_windows(sequence), dtype=jnp.int32)
        random_key = jax.random.PRNGKey(0)
        embeddings = []
        for start in range(0, len(tokens), batch_size):
            output = self.forward_fn.apply(self.parameters, random_key,
                                           tokens[start:start + batch_size])
            embeddings.append(output[f'embeddings_{REPRESENTATION_LAYER}'])
        embeddings = jnp.concatenate(embeddings)

        # Exclude CLS and padding, retaining one mean vector per genome window.
        embeddings = embeddings[:, 1:, :]
        padding_mask = jnp.expand_dims(tokens[:, 1:] != self.tokenizer.pad_token_id, axis=-1)
        sequence_lengths = jnp.sum(padding_mask, axis=1)
        if np.any(np.asarray(sequence_lengths) == 0):
            raise ValueError(f'Tokenizer produced an empty genome window for {file_path}')
        mean_embeddings = jnp.sum(embeddings * padding_mask, axis=1) / sequence_lengths
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('wb') as handle:
            np.save(handle, np.asarray(mean_embeddings))
        return output_path


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i', '--input-dir', '--input_dir', type=Path, required=True,
                        help='Directory containing genome assemblies (.fasta, .fa, .fna, or .fas)')
    parser.add_argument('-o', '--output-dir', '--output_dir', type=Path,
                        help='Output .npy directory; defaults to the input directory')
    parser.add_argument('--batch-size', type=positive_int, default=4,
                        help='Genome windows per inference batch (default: 4)')
    return parser


def get_args(argv=None):
    return get_parser().parse_args(argv)


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    if not args.input_dir.is_dir():
        parser.error(f'Input directory does not exist: {args.input_dir}')
    files = sorted(path for path in args.input_dir.iterdir()
                   if path.is_file() and path.suffix.lower() in FASTA_SUFFIXES)
    if not files:
        parser.error(f'No FASTA assemblies found in {args.input_dir}')
    if len({path.stem for path in files}) != len(files):
        parser.error('Genome FASTA filenames must have unique stems to avoid overwriting embeddings')
    output_dir = args.output_dir or args.input_dir
    embedder = GenomicEmbeddingGenerator()
    for path in files:
        output_path = output_dir / f'{path.stem}.npy'
        embedder.embed_based_on_token(path, batch_size=args.batch_size, output_path=output_path)
        print(f'Saved {output_path}')


if __name__ == '__main__':
    main()
