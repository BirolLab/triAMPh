"""Compare the pre-cleanup HLP implementation with the current standalone predictor.

Run with the same CPU dependencies available for both versions:
  python tests/comparison_hlp.py --legacy-root /path/to/legacy

The legacy root must contain the pre-cleanup HLP/ source directory; this external
source is not included in the release. Both implementations use the selected
weights in data/weights and the current selected architecture defaults. Supply
--selected-run-log to independently check those defaults against a historical run,
and --original-weights / --original-projector to check the copied weights' provenance.
Omitted provenance checks are recorded as unavailable, not as passing comparisons.

Legacy source is executed with only import wiring and removal of informational
logging (its Python 3.12 f-string syntax does not parse on Python 3.10).
"""
import argparse
import ast
import hashlib
import json
import logging
import shutil
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
import dgl
import sklearn
from sklearn.metrics import f1_score
from src.HLP.cli import main as current_main
import src.HLP.cli as current_cli
from src.HLP.dataset import PairGraph
from src.HLP.model import Projector, triAMPh
from src.HLP.utils import DEFAULTS, META_PATHS
from src.utils import read_pairs


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def legacy_module(name, source, injected=None):
    module = types.ModuleType(name)
    if injected:
        module.__dict__.update(injected)
    exec(compile(source, name, 'exec'), module.__dict__)
    return module


def macro_f1(frame, score_column):
    scores = frame[score_column].to_numpy()
    predictions = scores >= 0.5
    labels = frame.Label.to_numpy()
    return float(np.mean([f1_score(labels[frame.Pathogens == pathogen], predictions[frame.Pathogens == pathogen], zero_division=0)
                          for pathogen in sorted(frame.Pathogens.unique())]))


def edge_codes(graph, relation, n_targets):
    src, dst = graph.edges(etype=relation)
    return np.sort(src.numpy().astype(np.int64) * n_targets + dst.numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-root', type=Path, required=True,
                        help='Directory containing the pre-cleanup HLP/ source directory')
    parser.add_argument('--selected-run-log', type=Path,
                        help='Optional original training log for independent parameter provenance')
    parser.add_argument('--original-weights', type=Path,
                        help='Optional original HLP checkpoint to compare with data/weights/HLP.pth')
    parser.add_argument('--original-projector', type=Path,
                        help='Optional original projector checkpoint to compare with the selected projector')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/implementation_comparison/HLP')
    args = parser.parse_args()
    legacy_path = args.legacy_root / 'HLP'
    for name in ('constants.py', 'utils.py', 'model.py', 'dataset.py', 'test.py'):
        if not (legacy_path / name).is_file():
            parser.error(f'Missing legacy source file: {legacy_path / name}')
    for path in (args.selected_run_log, args.original_weights, args.original_projector):
        if path is not None and not path.is_file():
            parser.error(f'Missing provenance input file: {path}')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(123)
    paths = {
        'test': ROOT / 'data/csvs/supervision_edges/test.csv',
        'message_passing': ROOT / 'data/csvs/message_passing_edges/mp_test.csv',
        'weights': ROOT / 'data/weights/HLP.pth',
        'projector': ROOT / 'data/weights/HLP_projection_matrices.pth',
        'peptides': ROOT / 'data/peptide_embeddings',
        'genomes': ROOT / 'data/genome_embeddings',
    }
    parameters = {'meta_paths': META_PATHS, **DEFAULTS}
    provenance = {'parameters_match_original_log': None, 'weights_match_original': None,
                  'projector_matches_original': None}
    if args.selected_run_log is not None:
        paths['selected_run_log'] = args.selected_run_log
        log = dict(line.split(':', 1) for line in args.selected_run_log.read_text().splitlines() if ':' in line)
        original_parameters = {
            'meta_paths': ast.literal_eval(log['Meta paths']),
            'han_in_size': int(log['HAN input size']), 'han_hidden_size': int(log['HAN Hidden size']),
            'han_num_heads': int(log['Number of attention heads for GAT']),
            'han_dropout': float(log['HAN Dropout']), 'sem_att_size': int(log['Semantic Attention Vector Size']),
            'p_percentile': float(log['Peptide Distance Percentile Cutoff']),
            'g_percentile': float(log['Genome Distance Percentile Cutoff']),
            'add_self_embeddings': log['Add Self Embeddings'] == 'True',
            'add_self_loops': log['Add Self Loops'] == 'True',
        }
        assert parameters == original_parameters, 'Current defaults differ from the supplied original run log'
        parameters = original_parameters
        provenance['parameters_match_original_log'] = True
    for argument, selected_key, report_key in (
            ('original_weights', 'weights', 'weights_match_original'),
            ('original_projector', 'projector', 'projector_matches_original')):
        original_path = getattr(args, argument)
        if original_path is not None:
            paths[argument] = original_path
            assert digest(paths[selected_key]) == digest(original_path), f'Selected {selected_key} differs from {original_path}'
            provenance[report_key] = True
    frame = read_pairs(paths['test'], labeled=True)
    context = read_pairs(paths['message_passing'])
    assert not frame.duplicated(['ID', 'Pathogens']).any()
    frame.loc[frame.Label == 1].to_csv(args.output / 'test_positive.csv', index=False)
    frame.loc[frame.Label == 0].to_csv(args.output / 'test_negative.csv', index=False)
    context.loc[context.Link == 'Positive'].to_csv(args.output / 'context_positive.csv', index=False)
    context.loc[context.Link == 'Negative'].to_csv(args.output / 'context_negative.csv', index=False)
    const = legacy_module('legacy_constants', (legacy_path / 'constants.py').read_text())
    helpers = legacy_module('legacy_utils', (legacy_path / 'utils.py').read_text())
    model_source = (legacy_path / 'model.py').read_text().replace('import constants\n', '')
    old = legacy_module('legacy_model', model_source, {'constants': const})
    data_source = (legacy_path / 'dataset.py').read_text().split('class triAMPhInductiveData:')[0]
    data_source = data_source.replace('import constants\n', '').replace('import utils\n', '')
    data_source = data_source.replace('from loguru import logger\n', '')
    removed_logs = sum('logger.info(' in line for line in data_source.splitlines())
    data_source = '\n'.join(line for line in data_source.splitlines() if 'logger.info(' not in line)
    numpy_alias_needed = not hasattr(np, 'concat')
    if numpy_alias_needed:
        data_source = data_source.replace('np.concat(', 'np.concatenate(')
    loader = legacy_module('legacy_dataset', data_source, {'constants': const, 'utils': helpers, 'logger': logging.getLogger('legacy_hlp')})
    print('Building original graph inputs', flush=True)
    data = loader.triAMPhTestData(
        str(args.output / 'context_positive.csv'), str(args.output / 'context_negative.csv'),
        str(args.output / 'test_positive.csv'), str(args.output / 'test_negative.csv'),
        str(paths['peptides']), str(paths['genomes']),
    )
    projector = old.Projector(1280, 512, 256).eval()
    model = old.triAMPh(**parameters).eval()
    projector.load_state_dict(torch.load(paths['projector'], map_location='cpu', weights_only=True))
    model.load_state_dict(torch.load(paths['weights'], map_location='cpu', weights_only=True))
    print('Running original HLP on all test pairs', flush=True)
    with torch.no_grad():
        p, g = projector(data.amp_embeddings, data.target_embeddings)
        pos, neg = model(p, g, data.graphs[0], data.graphs[1], data.graphs[2], torch.device('cpu'))
        scores = [torch.sigmoid(pos).numpy(), torch.sigmoid(neg).numpy()]
    peptides = {index: identifier for identifier, index in data.amp_idx.items()}
    pathogens = {index: identifier for identifier, index in data.target_idx.items()}
    pieces = []
    for graph, predictions, label in zip(data.graphs[1:], scores, [1, 0]):
        pi, gi = graph.edges(etype='is_active')
        pieces.append(pd.DataFrame({'ID': [peptides[int(i)] for i in pi], 'Pathogens': [pathogens[int(i)] for i in gi],
                                    'Label': label, 'Old Score': predictions}))
    old_frame = pd.concat(pieces, ignore_index=True)
    old_frame.to_csv(args.output / 'old_predictions.csv', index=False, float_format='%.17g')
    print('Running current HLP CLI on identical complete test inputs', flush=True)
    captured = {}
    save_original = current_cli.save_predictions
    def save_capture(frame, probabilities, *a, **kw):
        captured['frame'] = frame.copy()
        captured['scores'] = np.array(probabilities, copy=True)
        return save_original(frame, probabilities, *a, **kw)
    current_cli.save_predictions = save_capture
    try:
        current_main('test', ['--input', str(paths['test']), '--message-passing', str(paths['message_passing']),
                              '--weights', str(paths['weights']), '--projector-weights', str(paths['projector']),
                              '--protein-emb-dir', str(paths['peptides']), '--genomic-emb-dir', str(paths['genomes']),
                              '--output', str(args.output / 'new_predictions.csv'), '--device', 'cpu'])
    finally:
        current_cli.save_predictions = save_original
    new_frame = captured['frame'].assign(**{'Prediction Score': captured['scores']})
    np.save(args.output / 'new_probabilities.npy', captured['scores'])
    np.save(args.output / 'old_probabilities.npy', np.concatenate(scores))
    aligned = frame[['ID', 'Pathogens', 'Label']].merge(old_frame, on=['ID', 'Pathogens'], how='outer', validate='one_to_one', indicator=True, suffixes=('', '_old'))
    assert len(aligned) == len(frame) and aligned['_merge'].eq('both').all()
    assert aligned.Label.equals(aligned.Label_old)
    aligned = aligned.drop(columns=['_merge', 'Label_old']).merge(new_frame[['ID', 'Pathogens', 'Label', 'Prediction Score']], on=['ID', 'Pathogens'], how='outer', validate='one_to_one', indicator=True, suffixes=('', '_new'))
    assert len(aligned) == len(frame) and aligned['_merge'].eq('both').all()
    assert aligned.Label.equals(aligned.Label_new)
    aligned = aligned.drop(columns=['_merge', 'Label_new']).rename(columns={'Prediction Score': 'New Score'})
    aligned['Difference'] = aligned['New Score'].astype(float) - aligned['Old Score'].astype(float)
    aligned['Old Prediction'] = (aligned['Old Score'] >= 0.5).astype(int)
    aligned['New Prediction'] = (aligned['New Score'] >= 0.5).astype(int)
    aligned.to_csv(args.output / 'pair_comparison.csv', index=False, float_format='%.17g')
    report = {
        'model': 'HLP', 'rows': len(aligned), 'unique_pathogens': aligned.Pathogens.nunique(),
        'old_macro_f1': macro_f1(aligned, 'Old Score'), 'new_macro_f1': macro_f1(aligned, 'New Score'),
        'max_absolute_probability_difference': float(aligned.Difference.abs().max()),
        'mean_absolute_probability_difference': float(aligned.Difference.abs().mean()),
        'probabilities_exactly_equal': bool((aligned.Difference == 0).all()),
        'probabilities_equal_at_absolute_tolerance_1e_6': bool((aligned.Difference.abs() <= 1e-6).all()),
        'changed_labels': int((aligned['Old Prediction'] != aligned['New Prediction']).sum()),
        'threshold': 0.5, 'device': 'cpu', 'torch_threads': 1,
        'parameters': parameters,
        'provenance_checks': provenance,
        'versions': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__, 'torch': torch.__version__, 'dgl': dgl.__version__, 'sklearn': sklearn.__version__},
        'files': {key: {'path': str(path), 'sha256': digest(path)} for key, path in paths.items() if path.is_file()},
        'legacy_adapters': [
            'Loaded unchanged original model and test graph class with original constants/helpers wired explicitly.',
            f'Removed {removed_logs} informational logger.info lines with Python-3.12-only f-string syntax to execute on Python 3.10; computational code was unchanged.',
            'Routed remaining diagnostic logging through the standard logging module because loguru is unavailable.',
            'Split the same labeled test CSV into the positive/negative files required by the old loader; split the same message-passing CSV likewise (negative context is empty).',
            'Used the same selected weights and architecture for both implementations; independent historical parameter and checkpoint checks are recorded separately in provenance_checks (null means not supplied).',
            f'np.concat alias replaced by equivalent np.concatenate: {numpy_alias_needed}.',
            'Captured per-pair scores from the original forward pass and aligned by ID/Pathogens; the old evaluator only prints metrics.',
            'Captured current CLI probabilities before CSV serialization to avoid serialization roundoff in the comparison.',
        ],
        'legacy_source_hashes': {name: digest(legacy_path / name) for name in ['dataset.py', 'model.py', 'test.py', 'utils.py', 'constants.py']},
        'current_source_hashes': {str(path.relative_to(ROOT)): digest(path) for path in [ROOT/'src/HLP/dataset.py',ROOT/'src/HLP/model.py',ROOT/'src/HLP/cli.py',ROOT/'src/HLP/utils.py',ROOT/'src/utils.py']},
    }
    # Compare intermediate representations to explain even small numerical changes.
    print('Checking pooled features and graph topology', flush=True)
    current_data = PairGraph(context, frame, paths['peptides'], paths['genomes'])
    assert list(data.amp_idx) == sorted(set(context.ID) | set(frame.ID))
    assert list(data.target_idx) == sorted(set(context.Pathogens) | set(frame.Pathogens))
    report['pooled_feature_max_differences'] = {
        'peptides': float((data.amp_embeddings - current_data.amp_embeddings).abs().max()),
        'genomes': float((data.target_embeddings - current_data.target_embeddings).abs().max()),
    }
    current_projector = Projector(1280, 512, 256).eval()
    current_model = triAMPh(**parameters).eval()
    current_projector.load_state_dict(projector.state_dict())
    current_model.load_state_dict(model.state_dict())
    with torch.no_grad():
        np_, ng_ = current_projector(current_data.amp_embeddings, current_data.target_embeddings)
        old_completed = model.complete_graph(data.graphs[0], p, g, 15, 30, torch.device('cpu'))
        new_completed = current_model.complete_graph(current_data.message_graph, np_, ng_, 15, 30, torch.device('cpu'))
    report['graph_edges'] = {}
    for relation, target_count in [('is_active',len(pathogens)),('is_similar_p',len(peptides)),('is_similar_g',len(pathogens))]:
        a, b = edge_codes(old_completed,relation,target_count), edge_codes(new_completed,relation,target_count)
        report['graph_edges'][relation] = {'old': len(a), 'new': len(b), 'symmetric_difference': int(len(np.setxor1d(a,b)))}
    report['embedding_files_sha256'] = {
        **{str(paths['peptides']/f'{name}.npy'): digest(paths['peptides']/f'{name}.npy') for name in peptides.values()},
        **{str(paths['genomes']/f'{name}.npy'): digest(paths['genomes']/f'{name}.npy') for name in pathogens.values()},
    }
    per_pathogen = []
    for pathogen, pairs in aligned.groupby('Pathogens', sort=True):
        per_pathogen.append({'Pathogens': pathogen, 'Rows': len(pairs),
                             'OldF1': macro_f1(pairs, 'Old Score'), 'NewF1': macro_f1(pairs, 'New Score'),
                             'ClassDisagreements': int((pairs['Old Prediction'] != pairs['New Prediction']).sum())})
    pd.DataFrame(per_pathogen).to_csv(args.output / 'per_pathogen_comparison.csv', index=False)
    archived = args.output / 'reference_source/HLP'
    archived.mkdir(parents=True, exist_ok=True)
    for name in ['dataset.py', 'model.py', 'test.py', 'utils.py', 'constants.py']:
        if (legacy_path / name).resolve() != (archived / name).resolve():
            shutil.copy2(legacy_path / name, archived / name)
    if args.selected_run_log is not None and args.selected_run_log.resolve() != (args.output / 'selected_run_log.txt').resolve():
        shutil.copy2(args.selected_run_log, args.output / 'selected_run_log.txt')
    report['archived_old_source_directory'] = str(archived)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key,value in report.items() if key not in ['embedding_files_sha256', 'files', 'legacy_source_hashes', 'current_source_hashes']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
