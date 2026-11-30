"""Shared command implementation for XGBoost and SVM (no neural dependencies)."""
import pickle

from .utils import (check_disjoint, labels_from, load_features, parser_for,
                    positive_float, positive_int, read_config, read_pairs,
                    save_predictions, set_seed, validate_training_labels, write_json)


def gamma_value(value):
    return value if value in ('scale', 'auto') else positive_float(value)


def get_parser(family, action):
    parser = parser_for(family, action)
    if action == 'train':
        if family == 'XGBoost':
            parser.add_argument('--n-estimators', type=positive_int, default=1600)
            parser.add_argument('--max-depth', type=positive_int, default=12)
            parser.add_argument('--learning-rate', type=positive_float, default=0.01)
            parser.add_argument('--n-jobs', type=positive_int, default=1)
        else:
            parser.add_argument('--kernel', choices=['rbf', 'linear', 'poly', 'sigmoid'], default='rbf')
            parser.add_argument('--C', type=positive_float, default=1.0)
            parser.add_argument('--gamma', type=gamma_value, default='scale')
    return parser


def main(family, action, argv=None):
    args = get_parser(family, action).parse_args(argv)
    if family == 'XGBoost':
        from xgboost import XGBClassifier
    if action == 'train':
        set_seed(args.seed)
        train = read_pairs(args.train, labeled=True)
        validation = read_pairs(args.validation, labeled=True)
        validate_training_labels(train)
        check_disjoint(train, validation)
        features = load_features(train, args.protein_emb_dir, args.genomic_emb_dir, args.prot_emb_size, args.gen_emb_size)
        val_features = load_features(validation, args.protein_emb_dir, args.genomic_emb_dir, args.prot_emb_size, args.gen_emb_size)
        if family == 'XGBoost':
            model = XGBClassifier(n_estimators=args.n_estimators, max_depth=args.max_depth,
                                  learning_rate=args.learning_rate, objective='binary:logistic',
                                  eval_metric=['auc', 'logloss'], random_state=args.seed, n_jobs=args.n_jobs)
            model.fit(features, labels_from(train), eval_set=[(val_features, labels_from(validation))], verbose=False)
        else:
            from sklearn.svm import SVC
            model = SVC(kernel=args.kernel, C=args.C, gamma=args.gamma, probability=True, random_state=args.seed)
            model.fit(features, labels_from(train))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        weight_path = args.output_dir / (family + ('.json' if family == 'XGBoost' else '.pkl'))
        if family == 'XGBoost':
            model.save_model(weight_path)
            parameters = {k: getattr(args, k) for k in ('n_estimators', 'max_depth', 'learning_rate', 'n_jobs')}
        else:
            with weight_path.open('wb') as stream:
                pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
            parameters = {'kernel': args.kernel, 'C': args.C, 'gamma': args.gamma, 'probability': True}
        import sklearn
        write_json(args.output_dir / 'model_config.json', {
            'model': family, 'prot_emb_size': args.prot_emb_size, 'gen_emb_size': args.gen_emb_size,
            'parameters': parameters, 'seed': args.seed, 'sklearn_version': sklearn.__version__,
        })
        save_predictions(validation, model.predict_proba(val_features)[:, 1], args.output_dir / 'validation_predictions.csv', labeled=True)
        print(f'Model saved to {weight_path}')
    else:
        config = read_config(args, family)
        if config:
            args.prot_emb_size, args.gen_emb_size = config['prot_emb_size'], config['gen_emb_size']
        frame = read_pairs(args.input, labeled=action == 'test')
        features = load_features(frame, args.protein_emb_dir, args.genomic_emb_dir, args.prot_emb_size, args.gen_emb_size)
        if family == 'XGBoost':
            model = XGBClassifier()
            model.load_model(args.weights)
        else:
            with args.weights.open('rb') as stream:
                model = pickle.load(stream)
        if model.n_features_in_ != features.shape[1]:
            raise ValueError(f'Model expects {model.n_features_in_} features, got {features.shape[1]}')
        if list(model.classes_) != [0, 1]:
            raise ValueError('Expected a binary model with class labels 0 and 1')
        save_predictions(frame, model.predict_proba(features)[:, 1], args.output, args.threshold, labeled=action == 'test')
