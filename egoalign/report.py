"""Self-contained HTML readiness report from lerobot-eval results."""

import dataclasses
import html
import json
import math
import re

from gymnasium.utils import seeding
import numpy as np

from egoalign import charts
from egoalign import env
from egoalign import nudge
from egoalign import recover
from egoalign import replay
from egoalign import report_page

Z95 = 1.96
CHAIN = 10
NUDGES = {'slide': 'Cup moved during the reach',
          'push': 'Arm pushed off its path',
          'drop': 'Grip opened early in the lift'}
NAMES = {'blind': 'Blind replay', 'oracle': 'Told the position',
         'no reaction': 'Told, but no reaction', 'hover': 'Hover planner'}


@dataclasses.dataclass(frozen=True)
class Rate:
    """A success rate with its 95% Wilson interval over `n` trials."""

    value: float
    low: float
    high: float
    n: int

    def __str__(self):
        return (f'{self.value:.0%} [{self.low * 100:.0f}–{self.high:.0%}] '
                f'(n={self.n})')


def wilson(value, n):
    """95% Wilson interval for a success share `value` over `n` trials."""
    if not n:
        return Rate(value, 0.0, 1.0, 0)
    centre = value + Z95**2 / (2 * n)
    spread = Z95 * math.sqrt(value * (1 - value) / n + Z95**2 / (4 * n**2))
    scale = 1 + Z95**2 / n
    return Rate(value, max(0.0, (centre - spread) / scale),
                min(1.0, (centre + spread) / scale), n)


def overlaps(a, b):
    """Whether two rates' intervals overlap, so their gap may be chance."""
    return a.low <= b.high and b.low <= a.high


def load_runs(paths):
    """(runs, episodes) success flags from lerobot-eval's eval_info.json.

    Raises:
        ValueError: If a file holds no episodes or the lengths differ.
    """
    runs = []
    for path in paths:
        tasks = json.loads(path.read_text())['per_task']
        runs.append([bool(s) for task in tasks
                     for s in task['metrics']['successes']])
    if not runs[0] or len({len(run) for run in runs}) > 1:
        raise ValueError('runs need the same, non-zero number of episodes')
    return np.array(runs)


def load_stages(paths, count):
    """{stage: (runs, episodes) flags} from the stages.jsonl beside each path.

    Returns:
        None if any run has no log, or one not of `count` episodes.
    """
    runs = []
    for path in paths:
        log = path.with_name('stages.jsonl')
        if not log.exists():
            return None
        runs.append([json.loads(line) for line in
                     log.read_text(encoding='utf-8').splitlines()])
        if len(runs[-1]) != count:
            return None
    return {s: np.array([[e[s] for e in run] for run in runs])
            for s in env.STAGES}


def episodes(seed, n, radius):
    """Recomputes the (mug offset, nudge kind) of `n` seeded test episodes.

    Mirrors the draw order of `PickMugEnv.reset`.
    """
    offsets, kinds = [], []
    for i in range(n):
        rng = seeding.np_random(seed + i)[0]
        offsets.append(rng.uniform(-radius, radius, 2))
        kinds.append(str(rng.choice(nudge.KINDS)))
    return np.array(offsets), np.array(kinds)


def rate(runs):
    """Mean rate; the interval counts each position once, not once per run."""
    return wilson(float(runs.mean()), runs.shape[1])


def verdict(normal, disturbed, target):
    """Returns (css class, headline, explanation); unsure unless proven."""
    known = [r for r in (normal, disturbed) if r]
    if any(r.high < target for r in known):
        return ('below', 'Not ready',
                f'The success rate is below the {target:.0%} target, even '
                'allowing for chance.')
    if not disturbed:
        return ('unsure', 'Not enough evidence',
                'This policy has not been tested with anything going wrong.')
    if any(r.low < target for r in known):
        return ('unsure', 'Not enough evidence',
                f'The {target:.0%} target is within the margin of error. More '
                'test episodes are needed to tell.')
    return ('meets', 'Meets the target in simulation',
            'The next step is a supervised trial on a real robot. This report '
            'cannot show that the policy is safe or ready to deploy.')


def _baselines(paths, seed, n, radius, robot):
    """Reference rates as {disturb: {name: Rate}}, for matching tests only.

    Also returns their stage rates as {disturb: {name: {stage: Rate}}}.
    """
    found, stages = {False: {}, True: {}}, {False: {}, True: {}}
    for path in paths:
        data = json.loads(path.read_text())
        if data['seed'] != seed or data['radius'] != radius:
            raise ValueError(f'{path} used another seed or radius')
        if data.get('robot', robot) != robot:
            raise ValueError(f'{path} is for {data["robot"]}, not {robot}')
        for name, wins in data['scores'].items():
            if len(wins) != n:
                raise ValueError(f'{path} has {len(wins)} episodes, not {n}')
            found[data['disturb']][name] = rate(np.array([wins]))
        for name, flags in data.get('stages', {}).items():
            if any(len(flags[s]) != n for s in env.STAGES):
                raise ValueError(f'{path} has stages for other episodes')
            stages[data['disturb']][name] = {
                s: rate(np.array([flags[s]])) for s in env.STAGES}
    return found, stages


def _tile(label, value, note):
    return (f'<div class="tile"><span>{label}</span><strong>{value}</strong>'
            f'<small>{note}</small></div>')


def _each_run(runs):
    if len(runs) == 1:
        return ''
    return '</small><small>Each run: ' + ', '.join(
        str(rate(run[None])) for run in runs)


def _range(r):
    return f'{r.low:.0%} to {r.high:.0%} (n={r.n})'


def _table(head, rows):
    cells = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>'
                    for row in rows)
    return ('<div class="scroll"><table><thead><tr>'
            + ''.join(f'<th>{h}</th>' for h in head)
            + f'</tr></thead><tbody>{cells}</tbody></table></div>')


def run_names(paths):
    """'Seed 2' for results in an `eval_2_...` folder, otherwise 'Run 1'."""
    found = [re.match(r'eval_(\d+)_', path.parent.name) for path in paths]
    return [f'Seed {m[1]}' if m else f'Run {i}'
            for i, m in enumerate(found, 1)]


def _rates_section(tests, references, target, names):
    parts, table, close = [], [], []
    for title, runs, disturb in tests:
        rows = [('Fine-tuned policy', rate(runs), True)] + [
            (NAMES.get(name, name), r, False)
            for name, r in references[disturb].items()]
        rows.sort(key=lambda row: row[1].value)
        near = [name for name, r, mine in rows
                if not mine and overlaps(r, rate(runs))]
        if near:
            close.append(f'{title}: its interval overlaps {", ".join(near)}, '
                         'so that difference may be chance.')
        if len(runs) > 1:
            policy = next(i for i, row in enumerate(rows) if row[2])
            rows[policy] = ('Average of runs', *rows[policy][1:])
            rows[policy + 1:policy + 1] = [
                (name, rate(run[None]), True) for name, run in zip(names, runs)]
        parts.append(f'<figure><figcaption>{title}</figcaption>'
                     f'{charts.intervals(rows, target)}</figure>')
        table += [(title, html.escape(name), f'{r.value:.0%}', _range(r))
                  for name, r, _ in rows]
    return ('<section><h2>Success rates</h2><p>Dots are measured rates and '
            'bars are 95% intervals. Blue is the fine-tuned policy. The '
            'dashed line is the '
            f'{target:.0%} target.</p><div class="pair">{"".join(parts)}</div>'
            + ''.join(f'<p>{c}</p>' for c in close)
            + '<details><summary>Show as a table</summary>'
            + _table(('Test', 'Method', 'Success', '95% interval'), table)
            + '</details></section>')


def _map_section(tests, offsets, radius):
    parts = [f'<figure><figcaption>{title}</figcaption>'
             f'{charts.positions(offsets, runs.mean(0), radius)}</figure>'
             for title, runs, _ in tests]
    mixed = ('<span class="key mixed"><i></i>Some runs lifted it</span>'
             if len(tests[0][1]) > 1 else '')
    rows = [(f'{x * 100:+.1f}', f'{y * 100:+.1f}',
             *(f'{runs[:, i].sum()}/{len(runs)}' for _, runs, _ in tests))
            for i, (x, y) in enumerate(offsets)]
    return ('<section><h2>Where it fails</h2><p>Starting cup positions in '
            'centimetres from the demo\'s cup, seen from above. Up is away '
            'from the robot and left is its left.</p><div class="legend">'
            f'<span class="key lifted"><i></i>Lifted</span>{mixed}'
            '<span class="key failed"><b>×</b>Failed</span></div>'
            f'<div class="pair">{"".join(parts)}</div>'
            '<details><summary>Show as a table</summary>'
            + _table(('Forward [cm]', 'Left [cm]',
                      *(f'{t[0]}, runs lifted' for t in tests)), rows)
            + '</details></section>')


def load_fired(paths):
    """Counts (fired, logged) nudges from the logs beside eval_info.json files.

    Returns:
        None if any run has no log.
    """
    fired = []
    for path in paths:
        log = path.with_name('nudges.jsonl')
        if not log.exists():
            return None
        fired += [json.loads(line)['fired'] for line in
                  log.read_text(encoding='utf-8').splitlines()]
    return sum(fired), len(fired)


def _fired_note(fired):
    if fired is None:
        return 'Whether each problem occurred was not logged.'
    return (f'The problem occurred in {fired[0]} of {fired[1]} episodes; the '
            'rest count as they ended.')


def _nudge_section(runs, kinds, fired, recovery):
    rows = []
    for kind, name in NUDGES.items():
        picked = runs[:, kinds == kind]
        if picked.size:
            r = rate(picked)
            seen = kind in recover.TRAIN_KINDS
            trained = ['Yes' if seen else 'No'] * recovery
            rows.append((name, *trained, f'{r.value:.0%}', _range(r)))
    note = (' Training data made with <code>--recoveries</code> has picks that '
            'start just after some of these problems, as marked. Success here '
            'does not show that a policy learned to correct mistakes: varied '
            'starting poses alone can give most of the same gain.') * recovery
    return ('<section><h2>When something goes wrong</h2><p>Each disturbed '
            'episode has one seeded problem. The grip opens only once the cup '
            'is lifted 3 cm, so a policy that never gets that far never meets '
            f'that problem. {_fired_note(fired)}{note}</p>'
            + _table(('Problem', *['In recovery training data'] * recovery,
                      'Success', '95% interval'), rows)
            + '</section>')


def _stage_section(tests, policy, references, scored):
    rows, unstaged = [], set()
    for (title, _, disturb), flags in zip(tests, policy):
        unstaged |= scored[disturb].keys() - references[disturb].keys()
        named = [('Fine-tuned policy', {s: rate(f) for s, f in flags.items()})
                 ] if flags else []
        named += [(NAMES.get(n, n), r) for n, r in references[disturb].items()]
        rows += [(title, html.escape(name), *(str(r[s]) for s in env.STAGES))
                 for name, r in named]
    if not rows:
        return ''
    missing = ('' if all(policy) else ' The fine-tuned policy\'s stages were '
               'not logged for every episode: run lerobot-eval with '
               '<code>--env.stage_log</code> into an empty folder.')
    if unstaged:
        missing += (' No stages for ' + ', '.join(
            NAMES.get(n, n) for n in sorted(unstaged))
                    + ': re-run <code>egoalign baseline --json</code>.')
    return ('<section><h2>How far it gets</h2><p>Partial credit per episode. '
            'Reached: the gripper came within '
            f'{env.REACH_DISTANCE * 100:.0f} cm of the cup. Grasped: the '
            'closed fingers held it. Lifted: it rose '
            f'{replay.LIFT_SUCCESS * 100:.0f} cm, which is success.{missing}'
            '</p>' + _table(('Test', 'Method', *(s.capitalize()
                                                 for s in env.STAGES)), rows)
            + '</section>')


def _chain_section(tests):
    steps = np.arange(1, CHAIN + 1)
    series = []
    for title, runs, disturb in tests:
        # Averaged per run: a robot uses one trained policy, not a blend.
        each = [rate(run[None]) for run in runs]
        curves = [np.mean([getattr(r, part) ** steps for r in each], 0)
                  for part in ('value', 'low', 'high')]
        series.append((title, *curves, 'disturb' if disturb else 'normal'))
    legend = ''.join(f'<span class="key {css}"><i></i>{name}</span>'
                     for name, *_, css in series)
    needed = 0.9 ** (1 / CHAIN)
    rows = [(k, *(f'{line[k - 1]:.1%}' for _, line, *_ in series))
            for k in steps]
    return ('<section><h2>Several tasks in a row</h2><p>What these rates would '
            f'imply for back-to-back tasks. Finishing {CHAIN} in a row nine '
            f'times out of ten needs {needed:.1%} per task.</p>'
            f'<div class="split"><figure><div class="legend">{legend}</div>'
            f'{charts.chain(series)}</figure>'
            '<aside><h3>This is arithmetic, not a test</h3><p>It assumes each '
            'task succeeds or fails independently, at the measured rate. '
            'With several training runs, the line averages the runs. Real '
            'failures often leave a mess that makes the next task harder, so '
            'the true figure could be lower.</p></aside></div>'
            '<details><summary>Show as a table</summary>'
            + _table(('Tasks in a row', *(t[0] for t in tests)), rows)
            + '</details></section>')


def build(normal, disturbed, baselines, seed, radius, title, target,
          robot='panda', recovery=True):
    """Returns the report page.

    Args:
        normal: eval_info.json paths, one per training run.
        disturbed: The same for the disturbed test; may be empty.
        baselines: Paths written by `egoalign baseline --json`.
        seed: First episode seed of every test.
        radius: Half-width of the square of mug offsets [m].
        title: Page title.
        target: Success rate needed per task.
        robot: Key of `arms.ARMS` that was tested.
        recovery: Whether the training data may hold recoveries, which
            adds which problems they cover.

    Raises:
        ValueError: If the results do not describe the same test episodes.
    """
    tests = [('Normal test', load_runs(normal), False)]
    if disturbed:
        tests.append(('Disturbed test', load_runs(disturbed), True))
    count = tests[0][1].shape[1]
    if tests[-1][1].shape != tests[0][1].shape:
        raise ValueError('normal and disturbed tests differ in length or runs')
    offsets, kinds = episodes(seed, count, radius)
    references, stage_refs = _baselines(baselines, seed, count, radius, robot)
    rates = [rate(runs) for _, runs, _ in tests]
    css, headline, why = verdict(rates[0], rates[1] if disturbed else None,
                                 target)
    tiles = [_tile(name, f'{r.value:.0%}',
                   f'95% interval {_range(r)}{_each_run(runs)}')
             for (name, runs, _), r in zip(tests, rates)]
    if not disturbed:
        tiles.append(_tile('Disturbed test', 'Not run', 'Required for a pass'))
    tiles.append(_tile('Evidence', f'{count} positions',
                       f'{len(tests[0][1])} training run'
                       f'{"s" * (len(tests[0][1]) > 1)}, simulation only'))
    sections = [_rates_section(tests, references, target,
                               run_names(normal)),
                _map_section(tests, offsets, radius)]
    if disturbed:
        sections.append(_nudge_section(tests[1][1], kinds,
                                       load_fired(disturbed), recovery))
    stages = [load_stages(normal, count)]
    if disturbed:
        stages.append(load_stages(disturbed, count))
    sections += [_stage_section(tests, stages, stage_refs, references),
                 _chain_section(tests)]
    return report_page.PAGE.format(
        title=html.escape(title), css=css, headline=headline, why=why,
        tiles=''.join(tiles), sections=''.join(sections),
        style=report_page.STYLE, script=report_page.SCRIPT,
        seeds=f'{seed} to {seed + count - 1}')
