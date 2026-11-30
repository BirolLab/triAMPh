"""Standalone HLP training, labeled evaluation, and unlabeled prediction."""
import argparse
from pathlib import Path

from src.utils import (DATA, calculate_metrics, check_disjoint, labels_from, parser_for,
                       positive_float, positive_int, probability, read_config, read_pairs,
                       save_predictions, set_seed, validate_training_labels, write_json)
from .utils import DEFAULTS, META_PATHS


def percentile(value):
    value = float(value)
    if not 0 <= value <= 100:
        raise argparse.ArgumentTypeError('percentile must be between 0 and 100')
    return value


def get_parser(action):
    parser = parser_for('HLP', action)
    parser.add_argument('--device', default='auto', help='auto, cpu, or a torch device such as cuda:0')
    parser.add_argument('--message-passing', type=Path, default=DATA / 'csvs/message_passing_edges' / ('mp_train.csv' if action == 'train' else 'mp_test.csv'))
    parser.add_argument('--han-input-size', type=positive_int, default=DEFAULTS['han_in_size'])
    parser.add_argument('--han-hidden-size', type=positive_int, default=DEFAULTS['han_hidden_size'])
    parser.add_argument('--n-heads', type=positive_int, default=DEFAULTS['han_num_heads'])
    parser.add_argument('--semantic-att-size', type=positive_int, default=DEFAULTS['sem_att_size'])
    parser.add_argument('--dropout', type=probability, default=DEFAULTS['han_dropout'], help='Dropout fraction (0 to 1)')
    parser.add_argument('--p-percentile', type=percentile, default=DEFAULTS['p_percentile'])
    parser.add_argument('--g-percentile', type=percentile, default=DEFAULTS['g_percentile'])
    parser.add_argument('--self-embeddings', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--self-loops', action=argparse.BooleanOptionalAction, default=True)
    if action == 'train':
        parser.add_argument('--validation-message-passing', type=Path, default=DATA / 'csvs/message_passing_edges/mp_validation.csv')
        parser.add_argument('--inductive', action=argparse.BooleanOptionalAction, default=True, help='Require disjoint training/validation peptides, including graph context')
        parser.add_argument('--learning-rate', '--lr', type=positive_float, default=0.0001)
        parser.add_argument('--epochs', type=positive_int, default=2000)
        parser.add_argument('--patience', type=positive_int, default=2000, help='Stop after this many epochs without a validation-loss improvement')
        parser.add_argument('--epsilon', type=float, default=0.0001)
    else:
        parser.add_argument('--projector-weights', type=Path, help='Defaults to HLP_projection_matrices.pth beside --weights')
    return parser


def model_parameters(args):
    return {
        'meta_paths': META_PATHS, 'han_in_size': args.han_input_size,
        'han_hidden_size': args.han_hidden_size, 'han_num_heads': args.n_heads,
        'han_dropout': args.dropout, 'sem_att_size': args.semantic_att_size,
        'p_percentile': args.p_percentile, 'g_percentile': args.g_percentile,
        'add_self_embeddings': args.self_embeddings, 'add_self_loops': args.self_loops,
    }


def graph_scores(model, projector, data, device):
    p, g = projector(data.amp_embeddings, data.target_embeddings)
    return model.score_pairs(p, g, data.message_graph, data.query_graph, device)


def main(action, argv=None):
    args = get_parser(action).parse_args(argv)
    import numpy as np
    import pandas as pd
    import torch
    from .dataset import PairGraph
    from .model import Projector, triAMPh

    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    parameters = model_parameters(args)
    if action != 'train':
        config = read_config(args, 'HLP')
        if config:
            args.prot_emb_size, args.gen_emb_size = config['prot_emb_size'], config['gen_emb_size']
            parameters = config['parameters']
    else:
        if not np.isfinite(args.epsilon) or args.epsilon < 0:
            raise ValueError('epsilon must be finite and nonnegative')
        set_seed(args.seed)
        torch.manual_seed(args.seed)
    projector = Projector(args.prot_emb_size, args.gen_emb_size, parameters['han_in_size']).to(device)
    model = triAMPh(**parameters).to(device)
    message = read_pairs(args.message_passing)

    def make_data(frame, context):
        return PairGraph(context, frame, args.protein_emb_dir, args.genomic_emb_dir, args.prot_emb_size, args.gen_emb_size).to(device)

    if action == 'train':
        train = read_pairs(args.train, labeled=True)
        validation = read_pairs(args.validation, labeled=True)
        validate_training_labels(train)
        check_disjoint(train, validation)
        training_links = message
        if 'Label' in message or 'Link' in message:
            training_links = message.loc[labels_from(message) == 1]
        check_disjoint(training_links, validation)
        train_data = make_data(train, message)
        validation_data = make_data(validation, read_pairs(args.validation_message_passing))
        if args.inductive and train_data.peptide_ids.intersection(validation_data.peptide_ids):
            raise ValueError('Inductive training requires disjoint train/validation peptide IDs, including message-passing context; use --no-inductive for pair-disjoint transductive splits')
        y = torch.as_tensor(labels_from(train), dtype=torch.float32, device=device)
        val_y = torch.as_tensor(labels_from(validation), dtype=torch.float32, device=device)
        class_weights = torch.where(y == 1, (len(y) - y.sum()) / y.sum(), 1.0)
        loss_fn = torch.nn.BCEWithLogitsLoss(weight=class_weights / class_weights.mean())
        val_loss_fn = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(list(model.parameters()) + list(projector.parameters()), lr=args.learning_rate)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        model_path = args.output_dir / 'HLP.pth'
        projector_path = args.output_dir / 'HLP_projection_matrices.pth'
        best_f1, best_loss, stale, history = -1.0, float('inf'), 0, []
        for epoch in range(args.epochs):
            model.train()
            projector.train()
            optimizer.zero_grad()
            loss = loss_fn(graph_scores(model, projector, train_data, device), y)
            loss.backward()
            optimizer.step()
            model.eval()
            projector.eval()
            with torch.no_grad():
                val_logits = graph_scores(model, projector, validation_data, device)
                val_loss = val_loss_fn(val_logits, val_y).item()
                scores = torch.sigmoid(val_logits).cpu().numpy()
            report = calculate_metrics(labels_from(validation), scores, validation.Pathogens)
            history.append({'Epoch': epoch, 'TrainingLoss': loss.item(), 'ValidationLoss': val_loss, **report})
            if report['MacroF1'] > best_f1:
                best_f1 = report['MacroF1']
                torch.save(model.state_dict(), model_path)
                torch.save(projector.state_dict(), projector_path)
                write_json(args.output_dir / 'model_config.json', {
                    'model': 'HLP', 'prot_emb_size': args.prot_emb_size, 'gen_emb_size': args.gen_emb_size,
                    'parameters': parameters, 'learning_rate': args.learning_rate, 'seed': args.seed,
                    'inductive': args.inductive, 'best_epoch': epoch, 'validation_macro_f1': best_f1,
                })
            print(f"Epoch {epoch}: validation MacroF1={report['MacroF1']:.6f}")
            if val_loss + args.epsilon < best_loss:
                best_loss, stale = val_loss, 0
            else:
                stale += 1
            if stale >= args.patience:
                break
        pd.DataFrame(history).to_csv(args.output_dir / 'validation_metrics.csv', index=False)
        model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
        projector.load_state_dict(torch.load(projector_path, weights_only=True, map_location=device))
        with torch.no_grad():
            scores = torch.sigmoid(graph_scores(model, projector, validation_data, device)).cpu().numpy()
        save_predictions(validation, scores, args.output_dir / 'validation_predictions.csv', labeled=True)
        print(f'Best model and projector saved to {args.output_dir}')
    else:
        projector_path = args.projector_weights or args.weights.parent / 'HLP_projection_matrices.pth'
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
        projector.load_state_dict(torch.load(projector_path, map_location=device, weights_only=True))
        model.eval()
        projector.eval()
        frame = read_pairs(args.input, labeled=action == 'test')
        data = make_data(frame, message)
        with torch.no_grad():
            scores = torch.sigmoid(graph_scores(model, projector, data, device)).cpu().numpy()
        save_predictions(frame, scores, args.output, args.threshold, labeled=action == 'test')
