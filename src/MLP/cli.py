"""Training and inference with validation-based checkpoint selection."""
from src.utils import (calculate_metrics, check_disjoint, labels_from, load_features,
                       parser_for, positive_float, positive_int, read_config, read_pairs,
                       save_predictions, set_seed, validate_training_labels, write_json)


def get_parser(action):
    parser = parser_for('MLP', action)
    parser.add_argument('--device', default='auto', help='auto, cpu, or a torch device such as cuda:0')
    parser.add_argument('--batch-size', type=positive_int, default=32)
    parser.add_argument('--divisor', type=positive_int, default=2)
    if action == 'train':
        parser.add_argument('--learning-rate', '--learning_rate', '--lr', type=positive_float, default=0.0001)
        parser.add_argument('--epochs', type=positive_int, default=50)
    return parser


def probabilities(model, features, p_dim, batch_size, device):
    import torch
    model.eval()
    chunks = []
    with torch.no_grad():
        for batch in torch.from_numpy(features).split(batch_size):
            batch = batch.to(device)
            chunks.append(torch.sigmoid(model(batch[:, :p_dim], batch[:, p_dim:])).cpu())
    return torch.cat(chunks).numpy()


def main(action, argv=None):
    args = get_parser(action).parse_args(argv)
    import torch
    import pandas as pd
    from .model import triAMPh_MLP

    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if action != 'train':
        config = read_config(args, 'MLP')
        if config:
            args.prot_emb_size, args.gen_emb_size = config['prot_emb_size'], config['gen_emb_size']
            args.divisor = config['parameters']['divisor']
    if args.divisor < 2:
        raise ValueError('divisor must be at least 2')
    if action == 'train':
        if args.batch_size < 2:
            raise ValueError('MLP training needs batch-size >= 2 for batch normalization')
        set_seed(args.seed)
        torch.manual_seed(args.seed)
    model = triAMPh_MLP(args.prot_emb_size + args.gen_emb_size, torch.nn.ReLU(), args.divisor).to(device)
    if action == 'train':
        train = read_pairs(args.train, labeled=True)
        validation = read_pairs(args.validation, labeled=True)
        validate_training_labels(train)
        check_disjoint(train, validation)
        features = load_features(train, args.protein_emb_dir, args.genomic_emb_dir, args.prot_emb_size, args.gen_emb_size)
        val_features = load_features(validation, args.protein_emb_dir, args.genomic_emb_dir, args.prot_emb_size, args.gen_emb_size)
        x = torch.from_numpy(features)
        y = torch.from_numpy(labels_from(train)).float()
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=((len(y) - y.sum()) / y.sum()).to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        weight_path = args.output_dir / 'MLP.pth'
        best, history = -1.0, []
        for epoch in range(args.epochs):
            model.train()
            batches = list(torch.randperm(len(x)).split(args.batch_size))
            # Retain every sample while avoiding an invalid singleton BatchNorm batch.
            if len(batches) > 1 and len(batches[-1]) == 1:
                final = batches.pop()
                batches[-1] = torch.cat((batches[-1], final))
            total_loss = 0.0
            for indices in batches:
                batch, labels = x[indices].to(device), y[indices].to(device)
                optimizer.zero_grad()
                logits = model(batch[:, :args.prot_emb_size], batch[:, args.prot_emb_size:])
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(indices)
            scores = probabilities(model, val_features, args.prot_emb_size, args.batch_size, device)
            report = calculate_metrics(labels_from(validation), scores, validation.Pathogens)
            history.append({'Epoch': epoch, 'TrainingLoss': total_loss / len(x), **report})
            if report['MacroF1'] > best:
                best = report['MacroF1']
                torch.save(model.state_dict(), weight_path)
                write_json(args.output_dir / 'model_config.json', {
                    'model': 'MLP', 'prot_emb_size': args.prot_emb_size, 'gen_emb_size': args.gen_emb_size,
                    'parameters': {'divisor': args.divisor}, 'learning_rate': args.learning_rate,
                    'seed': args.seed, 'best_epoch': epoch, 'validation_macro_f1': best,
                })
            print(f"Epoch {epoch}: validation MacroF1={report['MacroF1']:.6f}")
        pd.DataFrame(history).to_csv(args.output_dir / 'validation_metrics.csv', index=False)
        model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
        scores = probabilities(model, val_features, args.prot_emb_size, args.batch_size, device)
        save_predictions(validation, scores, args.output_dir / 'validation_predictions.csv', labeled=True)
        print(f'Best model saved to {weight_path}')
    else:
        model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
        frame = read_pairs(args.input, labeled=action == 'test')
        features = load_features(frame, args.protein_emb_dir, args.genomic_emb_dir, args.prot_emb_size, args.gen_emb_size)
        scores = probabilities(model, features, args.prot_emb_size, args.batch_size, device)
        save_predictions(frame, scores, args.output, args.threshold, labeled=action == 'test')
