# Peptide and pathogen embeddings

Run these scripts from the repository root after following the main
[installation instructions](../../README.md#installation). Both scripts support
`--help` without loading a model. Default peptide output paths resolve from the
repository; explicitly supplied relative paths resolve from your working directory.

| Script | Input | Output |
|---|---|---|
| [ESM2_embedding_generation.py](ESM2_embedding_generation.py) | Peptide FASTA, or existing ESM `.pt` representations | One `(residues, 1280)` `.npy` array per peptide |
| [NTv2_embedding_generation.py](NTv2_embedding_generation.py) | Directory of genome FASTA assemblies | One `(windows, 512)` `.npy` array per pathogen |

All predictors load these arrays and mean-pool their first dimension. Keep the
model and representation settings below when using the supplied predictor weights.

## Peptide embeddings from FASTA

Install [fair-esm](https://github.com/facebookresearch/esm) in the predictor environment:

```bash
python -m pip install fair-esm==2.0.0
```

Create a FASTA with one record per peptide. For example:

```fasta
>peptide_1
GIGKFLHSAKKFGKAFVGEIMNS
>peptide_2
KWKLFKKIGAVLKVL
```

Generate embeddings in one command:

```bash
python src/embedder/ESM2_embedding_generation.py \
  --input peptide.fasta --output-dir data/peptide_embeddings --device cpu
```

The script runs **esm2_t33_650M_UR50D** and saves **layer 33 per-residue
representations** directly to NumPy files. It replaces the previous two-step
workflow of `extract.py` with `--include per_tok --repr_layers 33` followed by
conversion. It preserves the original batch budget (4096 tokens), truncation
(1022 residues), and full-precision inference. BOS, EOS, and padding are excluded;
the script does not mean-pool the peptide representations.

The example produces `peptide_1.npy` and `peptide_2.npy`. As in the original ESM
extractor, the **entire stripped FASTA header** is the label, including spaces.
Headers must be unique and match CSV `ID` values exactly. Avoid adding descriptions
to headers unless they are part of those IDs. Path separators are not allowed in
labels. Empty sequences and existing outputs are rejected; add `--overwrite` to
replace existing files intentionally.

Useful options:

- `--device auto` uses CUDA when available, otherwise CPU. This is the default.
- `--device cuda:0` requires a CUDA-enabled PyTorch installation. `--nogpu` forces CPU.
- `--toks-per-batch 1024` reduces the batch budget when memory is limited.
- `--truncation-seq-length N` changes the residue limit; longer sequences are
  truncated with a warning. The default 1022 matches the original extraction.
- `--cache-dir PATH` selects a PyTorch hub directory with a `checkpoints/`
  subdirectory. Otherwise the standard PyTorch cache is used (`TORCH_HOME` can
  change its root). The first run downloads the model and contact-regression
  checkpoint when absent; the main model is approximately 2.5 GiB.

No external ESM checkout or personal filesystem path is required. Omitting
`--output-dir` in FASTA mode writes to the repository's `data/peptide_embeddings`.

### Convert previously extracted embeddings

If you already ran the original extraction command, reuse its `.pt` files:

```bash
python src/embedder/ESM2_embedding_generation.py \
  --input-dir output --output-dir data/peptide_embeddings
```

Conversion needs only PyTorch and NumPy. It reads `label` and `representations[33]`,
preserving every per-residue value. Files containing only mean representations
are not accepted. Only `.pt` files are processed; `--output-dir` defaults to the
input directory in this mode. This mode does not load or download ESM.

## Pathogen genome embeddings

Install the optional dependencies:

```bash
python -m pip install -r src/embedder/requirements-ntv2.txt
```

The requirements pin JAX 0.4.30, Haiku 0.0.13, and an
[NTv2-era upstream revision](https://github.com/instadeepai/nucleotide-transformer/tree/35e25b62bf90f0977abece66a590cd3497de873d).
They install the CPU JAX backend. A GPU setup needs a matching JAX/CUDA installation;
the script uses the devices made available by JAX.

Place one assembly per pathogen in a directory, using `.fasta`, `.fa`, `.fna`, or
`.fas` extensions. Filename stems must be unique and match the CSV `Pathogens`
values, including spaces. For example, `genomes/Escherichia coli.fasta` produces
`data/genome_embeddings/Escherichia coli.npy`.

```bash
JAX_PLATFORMS=cpu python src/embedder/NTv2_embedding_generation.py \
  --input-dir genomes --output-dir data/genome_embeddings --batch-size 4
```

The script uses **50M_multi_species_v2, layer 12**, with a 1000-token limit. It
concatenates contigs within each FASTA, uppercases nucleotides, and replaces bases
outside A/C/T/G/N with N. It preserves the original adaptive window boundaries,
then averages each window's token embeddings after removing CLS and masking
padding. The resulting array contains one 512-feature vector per window.

The first run downloads the NTv2 model if absent from the Hugging Face cache.
Use `--batch-size` to control inference memory. Omitting `--output-dir` writes
beside each input assembly. This script replaces existing genome `.npy` outputs.

## Using the outputs

Default predictor commands read `data/peptide_embeddings` and
`data/genome_embeddings`. If you use other directories, pass
`--protein-emb-dir PATH --genomic-emb-dir PATH` to train, test, or predict.
See the main README for [prediction commands](../../README.md#predict-peptidepathogen-pairs).
