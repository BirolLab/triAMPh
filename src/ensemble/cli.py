"""Train the stacking meta-learner or run the saved XGBoost + MLP + HLP ensemble."""
import argparse
import json
from pathlib import Path
import pickle

from src.utils import (DATA, ROOT, check_disjoint, labels_from, positive_float,
                       positive_int, probability, read_pairs, save_predictions,
                       validate_training_labels, write_json)
from .model import (BasePredictors, FEATURE_ORDER, SCORE_COLUMNS, ensemble_probabilities,
                    resolve_base_specs, validate_metalearner)


def get_parser(action):
    parser = argparse.ArgumentParser(
        description=f'{action.capitalize()} the XGBoost + MLP + HLP ensemble.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('-e', '--protein-emb-dir', type=Path, default=DATA / 'peptide_embeddings', help='Peptide .npy directory')
    parser.add_argument('-g', '--genomic-emb-dir', type=Path, default=DATA / 'genome_embeddings', help='Pathogen .npy directory')
    parser.add_argument('--prot-emb-size', type=positive_int, default=1280, help='Fallback peptide dimension for raw base checkpoints')
    parser.add_argument('--gen-emb-size', type=positive_int, default=512, help='Fallback pathogen dimension for raw base checkpoints')
    parser.add_argument('--mlp-divisor', type=positive_int, default=2, help='Fallback divisor for a raw MLP checkpoint')
    for name, filename in [('xgboost', 'XGBoost.json'), ('mlp', 'MLP.pth'), ('hlp', 'HLP.pth')]:
        parser.add_argument(f'--{name}-weights', type=Path, help=f'Override base weights; defaults to saved ensemble config or data/weights/{filename}')
        parser.add_argument(f'--{name}-config', type=Path, help='Override model_config.json (otherwise read beside base weights or from saved ensemble config)')
    parser.add_argument('--projector-weights', '--hlp-projector-weights', type=Path, help='Override HLP projector; defaults to saved ensemble config or HLP_projection_matrices.pth beside HLP weights')
    parser.add_argument('--device', default='auto', help='auto, cpu, or a torch device such as cuda:0')
    parser.add_argument('--batch-size', type=positive_int, default=32, help='MLP inference batch size')
    parser.add_argument('--message-passing', type=Path,
                        default=DATA / 'csvs/message_passing_edges' / ('mp_validation.csv' if action == 'train' else 'mp_test.csv'),
                        help='Known HLP graph context; positive edges must not overlap query pairs')
    if action == 'train':
        parser.add_argument('-t', '--train', type=Path, default=DATA / 'csvs/supervision_edges/validation.csv',
                            help='Labeled meta-training pairs held out from base-model fitting')
        parser.add_argument('-o', '--output-dir', type=Path, default=ROOT / 'results/ensemble', help='Directory for the new meta-learner and configuration')
        parser.add_argument('--validation', type=Path, help='Optional separate labeled evaluation split for the fitted meta-learner')
        parser.add_argument('--validation-message-passing', type=Path, help='HLP context for --validation (required with that option)')
        parser.add_argument('--C', type=positive_float, default=0.01, help='Logistic-regression inverse regularization strength')
        parser.add_argument('--max-iter', type=positive_int, default=100, help='Maximum logistic-regression iterations')
        parser.add_argument('--seed', type=int, default=0, help='Meta-learner random state')
    else:
        parser.add_argument('-t', '--input', type=Path, required=action == 'predict',
                            default=DATA / 'csvs/supervision_edges/test.csv' if action == 'test' else None,
                            help='Pairs to score; test requires labels, predict does not')
        parser.add_argument('-o', '--output', type=Path, default=ROOT / 'results/ensemble' / f'{action}_predictions.csv', help='Output predictions CSV')
        parser.add_argument('--metalearner', type=Path, default=DATA / 'weights/metalearner.pickle', help='Saved three-input meta-learner')
        parser.add_argument('--ensemble-config', type=Path, help='Defaults to ensemble_config.json beside --metalearner, when present')
        parser.add_argument('--threshold', type=probability, default=0.5, help='Final positive-class probability threshold')
    return parser


def _load_ensemble_config(args):
    path = args.ensemble_config or args.metalearner.parent / 'ensemble_config.json'
    if args.ensemble_config or path.is_file():
        metadata = json.loads(path.read_text())
        if metadata.get('model') != 'Ensemble' or metadata.get('feature_order') != list(FEATURE_ORDER):
            raise ValueError('Ensemble configuration must specify XGBoost, MLP, HLP feature order')
        if set(metadata.get('base_models', {})) != set(FEATURE_ORDER):
            raise ValueError('Ensemble configuration must specify all three base models')
        return metadata, path.resolve().parent
    return None, None


def _save_results(frame, base_scores, meta, output, threshold=0.5, labeled=False):
    annotated = frame.copy()
    for column, scores in zip(SCORE_COLUMNS, base_scores.T):
        annotated[column] = scores
    return save_predictions(annotated, ensemble_probabilities(meta, base_scores), output, threshold, labeled=labeled)


def main(action, argv=None):
    parser = get_parser(action)
    args = parser.parse_args(argv)
    if args.mlp_divisor < 2:
        parser.error('--mlp-divisor must be at least 2')
    if action == 'train':
        if (args.validation is None) != (args.validation_message_passing is None):
            parser.error('--validation and --validation-message-passing must be supplied together')
        frame = read_pairs(args.train, labeled=True)
        validate_training_labels(frame)
        validation = read_pairs(args.validation, labeled=True) if args.validation else None
        if validation is not None:
            check_disjoint(frame, validation)
        metadata, metadata_directory = None, None
    else:
        frame = read_pairs(args.input, labeled=action == 'test')
        metadata, metadata_directory = _load_ensemble_config(args)
        with args.metalearner.open('rb') as stream:
            meta = pickle.load(stream)
        validate_metalearner(meta)
    context = read_pairs(args.message_passing)
    if action == 'train' and validation is not None:
        positive_context = context.loc[labels_from(context) == 1] if 'Label' in context or 'Link' in context else context
        check_disjoint(positive_context, validation)
    specs = resolve_base_specs(args, metadata, metadata_directory)
    bases = BasePredictors(specs, args.protein_emb_dir, args.genomic_emb_dir, args.device, args.batch_size)
    base_scores = bases.scores(frame, context)
    if action == 'train':
        import sklearn
        from sklearn.linear_model import LogisticRegression
        meta = LogisticRegression(C=args.C, random_state=args.seed, n_jobs=-1,
                                  solver='lbfgs', penalty='l2', max_iter=args.max_iter, tol=0.0001)
        meta.fit(base_scores, labels_from(frame))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        meta_path = args.output_dir / 'metalearner.pickle'
        with meta_path.open('wb') as stream:
            pickle.dump(meta, stream, protocol=pickle.HIGHEST_PROTOCOL)
        write_json(args.output_dir / 'ensemble_config.json', {
            'schema_version': 1, 'model': 'Ensemble', 'feature_order': list(FEATURE_ORDER),
            'base_models': bases.metadata(args.output_dir), 'meta_parameters': meta.get_params(),
            'sklearn_version': sklearn.__version__, 'calibration_csv': str(args.train.resolve()),
            'calibration_message_passing_csv': str(args.message_passing.resolve()),
            'training_scope': 'Only the logistic-regression meta-learner is fitted; base checkpoints are frozen.',
        })
        print('Meta-training metrics below are in-sample for the fitted meta-learner.')
        _save_results(frame, base_scores, meta, args.output_dir / 'train_predictions.csv', labeled=True)
        if validation is not None:
            validation_context = read_pairs(args.validation_message_passing)
            validation_scores = bases.scores(validation, validation_context)
            _save_results(validation, validation_scores, meta, args.output_dir / 'validation_predictions.csv', labeled=True)
        print(f'Meta-learner saved to {meta_path}')
    else:
        _save_results(frame, base_scores, meta, args.output, args.threshold, labeled=action == 'test')
