"""Compares two training sets from `cloud/run_recovery.sh` result folders."""

import json

import numpy as np

from egoalign import nudge
from egoalign import recover
from egoalign import report

# Training sets, called arms of the experiment; not robots.
SETS = ('clean', 'recovery', 'varied')
RESAMPLES = 10000
# May differ between runs; 'eval' has a batch size set by the machine.
_FREE = ('seed', 'output_dir', 'job_name', 'resume', 'checkpoint_path', 'eval')
NOTE = """\
Rates carry 95% Wilson intervals; 'overlap' marks rows where they overlap, so
the two rates alone do not show a difference. Difference intervals pair the
training sets by cup position. They do not cover variation
between training runs: judge that from the spread across seeds. All seeds share
one demo and one generated dataset per training set, so they also cannot show
whether another demo or dataset would give the same result."""


def find(folders, arm, disturb):
    """Maps training seed to eval_info.json over one or more WORK folders.

    Raises:
        ValueError: If two folders hold the same training seed.
    """
    found = {}
    for folder in folders:
        pattern = f'{arm}/eval_*_{str(disturb).lower()}/eval_info.json'
        for path in folder.glob(pattern):
            seed = int(path.parent.name.split('_')[1])
            if seed in found:
                raise ValueError(f'{arm} seed {seed} appears twice: {path} '
                                 f'and {found[seed]}')
            found[seed] = path
    return dict(sorted(found.items()))


def paired_interval(diffs):
    """95% bootstrap interval of a mean difference, resampling positions."""
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(diffs), (RESAMPLES, len(diffs)))
    return tuple(np.percentile(diffs[picks].mean(1), (2.5, 97.5)))


def _row(label, base, other):
    diffs = other - base
    low, high = paired_interval(diffs)
    rates = [report.wilson(float(x.mean()), len(x)) for x in (base, other)]
    return (f'{label:>9}  {rates[0]!s:>22}  {rates[1]!s:>22}  '
            f'{diffs.mean() * 100:>+6.1f}  [{low * 100:+.1f}, '
            f'{high * 100:+.1f}]' + '  overlap' * report.overlaps(*rates))


def _kinds(trained):
    return ', '.join(k for k in nudge.KINDS
                     if (k in recover.TRAIN_KINDS) == trained)


def _problems(arms, paths):
    """Lines with each run's successes by problem, from its nudges.jsonl."""
    logs = [(arm, seed, path.with_name('nudges.jsonl'))
            for arm, found in zip(arms, paths) for seed, path in found.items()]
    if not all(log.exists() for *_, log in logs):
        return ['By problem: not logged for every run']
    lines = ['By problem, successes / episodes (never occurred)',
             'In recovery training data: ' + _kinds(True)
             + '. Not in it: ' + _kinds(False)]
    for arm, seed, log in logs:
        nudges = [json.loads(line) for line in
                  log.read_text(encoding='utf-8').splitlines()]
        if not nudges:
            raise ValueError(f'{log} is empty')
        cells = []
        for kind in nudge.KINDS:
            picked = [n for n in nudges if n['kind'] == kind]
            cells.append(f'{kind} {sum(n["success"] for n in picked)}/'
                         f'{len(picked)} '
                         f'({sum(not n["fired"] for n in picked)})')
        lines.append(f'{seed:>9}  {arm:<8}  ' + '  '.join(cells))
    return lines


def _same(values, what):
    """Returns True if known and equal, False if some are unknown.

    Raises:
        ValueError: If two known values differ.
    """
    known = {where: value for where, value in values.items()
             if value is not None}
    first = next(iter(known), None)
    for where, value in known.items():
        if value != known[first]:
            raise ValueError(f'{what} differ between {first} and {where}')
    return len(known) == len(values)


def _training(path, seed):
    """One run's settings, without those free to differ, and its base model.

    Either is None if unknown.
    """
    folder = path.parents[1] / f'train_{seed}'
    configs = sorted(folder.glob(
        'checkpoints/*/pretrained_model/train_config.json'))
    if not configs:
        return None, None
    config = json.loads(configs[-1].read_text(encoding='utf-8'))
    if config['seed'] != seed:
        raise ValueError(f'{folder} was trained with seed {config["seed"]}')
    config['dataset'].pop('root', None)
    # A resumed run names its own checkpoint here, not the base model.
    base = config.get('policy', {}).pop('pretrained_path', None)
    base = None if config.get('resume') else str(base)
    return {k: v for k, v in config.items() if k not in _FREE}, base


def check(folders, arms):
    """Returns warnings about what could not be checked.

    Raises:
        ValueError: If the folders come from different tests or settings.
    """
    warnings = []
    settings = {str(folder): (folder / 'settings.txt').read_text().strip()
                if (folder / 'settings.txt').exists() else None
                for folder in folders}
    if not _same(settings, 'settings.txt'):
        missing = ', '.join(k for k, v in settings.items() if v is None)
        warnings.append(
            f'no settings.txt in {missing}: cannot check the demo, the normal '
            'test\'s seeds or the disturbance version')
    runs = [(path, seed, disturb) for arm in arms for disturb in (False, True)
            for seed, path in find(folders, arm, disturb).items()]
    trained = {str(path): _training(path, seed) for path, seed, _ in runs}
    _same({path: base for path, (_, base) in trained.items()}, 'base models')
    if not _same({path: config for path, (config, _) in trained.items()},
                 'training settings'):
        warnings.append('some train_config.json files are missing: cannot '
                        'check that every run trained the same way')
    tested = {}
    for path, _, disturb in runs:
        if disturb:
            log = path.with_name('nudges.jsonl')
            tested[str(log)] = [
                (n['seed'], n['kind']) for n in map(
                    json.loads, log.read_text(encoding='utf-8').splitlines())
            ] if log.exists() else None
    if not _same(tested, 'disturbed test episodes'):
        warnings.append('some nudges.jsonl files are missing: cannot check '
                        'that every run met the same problems')
    return warnings


def summary(folders, base='clean', other='recovery'):
    """`other` minus `base`, per training seed and averaged, as text.

    Raises:
        ValueError: If no results are found or the runs are not comparable.
    """
    arms = base, other
    lines = [f'WARNING: {text}' for text in check(folders, arms)]
    lines += [''] * bool(lines)
    compared = False
    for title, disturb in (('Normal test', False), ('Disturbed test', True)):
        paths = [find(folders, arm, disturb) for arm in arms]
        if paths[0].keys() != paths[1].keys():
            raise ValueError(f'{title}: {base} has seeds {list(paths[0])}, '
                             f'{other} has {list(paths[1])}')
        if not paths[0]:
            lines += [f'{title}: no results yet', '']
            continue
        compared = True
        first, second = (report.load_runs(list(p.values())).astype(float)
                         for p in paths)
        if first.shape != second.shape:
            raise ValueError(f'{title}: the arms differ in test length')
        lines += [f'{title}, {first.shape[1]} positions, difference in points',
                  f'     seed  {base:>22}  {other:>22}    diff  95% interval']
        lines += [_row(str(seed), *pair)
                  for seed, *pair in zip(paths[0], first, second)]
        if len(first) > 1:
            lines.append(_row('average', first.mean(0), second.mean(0)))
        if disturb:
            lines += _problems(arms, paths)
        lines.append('')
    if not compared:
        raise ValueError('no eval_info.json found in these folders')
    return '\n'.join(lines + [NOTE])
