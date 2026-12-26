"""Readiness report: intervals, verdicts and recomputed test episodes."""

import json
import pathlib
import sys

import numpy as np
import pytest

from egoalign import baseline
from egoalign import cli
from egoalign import compare
from egoalign import env
from egoalign import export
from egoalign import nudge
from egoalign import report
from egoalign import sim

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'cloud'))
import make_synthetic_demo  # pylint: disable=wrong-import-position


def _eval(path, wins):
    path.write_text(json.dumps({'per_task': [{'metrics': {
        'successes': wins}}]}))
    return path


def test_wilson_matches_known_interval():
    r = report.wilson(0.62, 100)
    assert (round(r.low, 3), round(r.high, 3)) == (0.522, 0.709)
    assert str(r) == '62% [52–71%] (n=100)'
    assert report.overlaps(r, report.wilson(0.7, 100))
    assert not report.overlaps(r, report.wilson(0.9, 100))


def test_verdict_needs_enough_evidence():
    perfect, short = report.wilson(1.0, 200), report.wilson(1.0, 20)
    assert report.verdict(perfect, perfect, 0.95)[0] == 'meets'
    assert report.verdict(short, short, 0.95)[0] == 'unsure'
    assert report.verdict(perfect, None, 0.95)[0] == 'unsure'
    assert report.verdict(report.wilson(0.6, 100), None, 0.95)[0] == 'below'


def test_extra_runs_do_not_narrow_the_interval():
    one = np.array([[True] * 8 + [False] * 2])
    assert report.rate(one) == report.rate(np.repeat(one, 3, 0))


def test_page_escapes_title_and_rejects_mismatched_tests(tmp_path):
    normal = _eval(tmp_path / 'a.json', [True, False, True])
    rough = _eval(tmp_path / 'b.json', [False, False, True])
    (tmp_path / 'stages.jsonl').write_text(''.join(
        json.dumps({'seed': 7 + i, 'reached': True, 'grasped': i < 2,
                    'lifted': i == 0}) + '\n' for i in range(3)))
    page = report.build([normal], [rough], [], 7, 0.08, '<b>x</b>', 0.95)
    assert '<b>x</b>' not in page
    assert str(report.wilson(2 / 3, 3)) in page
    assert 'Disturbed test' in page
    with pytest.raises(ValueError, match='length'):
        report.build([normal], [_eval(tmp_path / 'c.json', [True])], [], 7,
                     0.08, 'x', 0.95)


def test_recomputed_episodes_match_the_env_draws(tmp_path, monkeypatch):
    demo = tmp_path / 'demo.npz'
    monkeypatch.setattr(sys, 'argv', ['make_synthetic_demo', str(demo)])
    make_synthetic_demo.main()
    offsets, kinds = report.episodes(5000, 3, 0.08)
    picks = env.PickMugEnv(demo, size=32, disturb=True)
    for i in range(3):
        _, info = picks.reset(seed=5000 + i)
        np.testing.assert_allclose(offsets[i], info['offset'])
        assert kinds[i] == picks.nudge.kind
    picks.close()


@pytest.mark.parametrize('oracle_wins', [True, False])
def test_min_oracle_stops_after_writing_the_scores(tmp_path, monkeypatch,
                                                   oracle_wins):
    demo = tmp_path / 'demo.npz'
    monkeypatch.setattr(sys, 'argv', ['make_synthetic_demo', str(demo)])
    make_synthetic_demo.main()

    def score(_, episodes, __, oracle, ___, hover):
        # Only the oracle may decide, not the hover planner scored after it.
        win = oracle and hover != oracle_wins
        return [dict.fromkeys(env.STAGES, win)] * episodes
    monkeypatch.setattr(baseline, 'score', score)
    scores = tmp_path / 'scores.json'
    args = ['baseline', str(demo), '--episodes', '2', '--min-oracle', '0.7',
            '--json', str(scores)]
    if oracle_wins:
        cli.main(args)
    else:
        with pytest.raises(SystemExit, match='oracle is below 70%'):
            cli.main(args)
    assert json.loads(scores.read_text())['scores']['oracle'] == (
        [oracle_wins] * 2)


def test_baseline_scores_carry_the_arms_own_area(tmp_path):
    demo = export.save_demo(
        tmp_path / 'demo.npz', make_synthetic_demo.scripted_pick((0.5, 0.0)),
        {'hfov_deg': 65.0, 'cam_pos': (1.0, 0.0, 0.6),
         'cam_rot': sim.look_at((1.0, 0.0, 0.6), (0.5, 0.0, 0.05))}, 'pick')
    scores, page = tmp_path / 'scores.json', tmp_path / 'report.html'
    cli.main(['baseline', str(demo), '--robot', 'so101', '--episodes', '1',
              '--seed', '7', '--json', str(scores)])
    data = json.loads(scores.read_text())
    assert (data['robot'], data['radius']) == ('so101', 0.06)
    assert data['stages']['oracle']['lifted'] == data['scores']['oracle']
    args = ['report', str(_eval(tmp_path / 'a.json', [True])), '--baselines',
            str(scores), '--seed', '7', '--out', str(page), '--robot']
    cli.main(args + ['so101'])
    assert page.exists()
    with pytest.raises(SystemExit, match='ur5e'):
        cli.main(args + ['ur5e', '--radius', '0.06'])


def test_unequal_run_counts_are_rejected(tmp_path):
    a = _eval(tmp_path / 'a.json', [True, False])
    b = _eval(tmp_path / 'b.json', [True, True])
    with pytest.raises(ValueError, match='runs'):
        report.build([a, b], [a], [], 7, 0.08, 'x', 0.95)


def _folder(root, seed, clean, recovery):
    for arm, wins in (('clean', clean), ('recovery', recovery)):
        out = root / arm / f'eval_{seed}_false'
        out.mkdir(parents=True)
        _eval(out / 'eval_info.json', wins)
    return root


def test_compare_and_report_merge_folders(tmp_path, capsys):
    one = _folder(tmp_path / 'one', 1, [False] * 4, [True] * 4)
    two = _folder(tmp_path / 'two', 2, [True, False] * 2, [True, False] * 2)
    text = compare.summary([one, two])
    assert '+100.0  [+100.0, +100.0]' in text
    assert '+50.0' in text and 'between training runs' in text
    assert text.count(']  overlap\n') == 2  # Seed 2 and the average.
    out = tmp_path / 'r.html'
    cli.main(['report', str(one), str(two), '--arm', 'recovery', '--seed', '1',
              '--out', str(out)])
    page = out.read_text(encoding='utf-8')
    assert 'Each run: 100% [51–100%] (n=4), 50%' in page
    assert 'Seed 2' in page and 'Average of runs' in page
    capsys.readouterr()


def test_compare_rejects_duplicates_and_missing_arms(tmp_path):
    one = _folder(tmp_path / 'one', 1, [True], [True])
    with pytest.raises(ValueError, match='twice'):
        compare.summary([one, _folder(tmp_path / 'two', 1, [True], [True])])
    (one / 'clean/eval_1_false/eval_info.json').unlink()
    with pytest.raises(ValueError, match='seeds'):
        compare.summary([one])


def test_compare_counts_problems_that_never_occurred(tmp_path):
    for arm in ('clean', 'recovery'):
        out = tmp_path / arm / 'eval_1_true'
        out.mkdir(parents=True)
        _eval(out / 'eval_info.json', [False, True])
        (out / 'nudges.jsonl').write_text('\n'.join(json.dumps(
            {'seed': 1, 'kind': 'drop', 'fired': won, 'success': won})
                                                    for won in (False, True)))
    text = compare.summary([tmp_path])
    assert 'drop 1/2 (1)' in text and 'Not in it: drop' in text
    assert 'WARNING: no settings.txt' in text


def test_compare_refuses_different_settings_training_or_tests(tmp_path):
    one = _folder(tmp_path / 'one', 1, [True], [True])
    two = _folder(tmp_path / 'two', 2, [True], [True])
    for folder, steps in ((one, 10), (two, 20)):
        (folder / 'settings.txt').write_text(f'steps={steps}')
    with pytest.raises(ValueError, match='settings.txt differ'):
        compare.summary([one, two])
    (two / 'settings.txt').write_text('steps=10')

    for folder, seed, steps in ((one, 1, 10), (two, 2, 20)):
        model = folder / f'clean/train_{seed}/checkpoints/1/pretrained_model'
        model.mkdir(parents=True)
        (model / 'train_config.json').write_text(json.dumps(
            {'seed': seed, 'steps': steps, 'dataset': {'root': str(folder)}}))
    with pytest.raises(ValueError, match='training settings differ'):
        compare.summary([one, two])

    for arm, seed in (('clean', 5), ('recovery', 6)):
        out = one / arm / 'eval_1_true'
        out.mkdir()
        _eval(out / 'eval_info.json', [True])
        (out / 'nudges.jsonl').write_text(json.dumps(
            {'seed': seed, 'kind': 'drop', 'fired': True, 'success': True}))
    with pytest.raises(ValueError, match='test episodes differ'):
        compare.summary([one])


def test_compare_ignores_the_base_model_only_of_resumed_runs(tmp_path):
    one = _folder(tmp_path / 'one', 1, [True], [True])

    def train(arm, resume, base):
        model = one / arm / 'train_1/checkpoints/1/pretrained_model'
        model.mkdir(parents=True, exist_ok=True)
        (model / 'train_config.json').write_text(json.dumps(
            {'seed': 1, 'resume': resume, 'dataset': {},
             'policy': {'pretrained_path': base}}))

    train('clean', False, 'base')
    train('recovery', True, 'train_1/checkpoints/last')
    assert 'Normal test' in compare.summary([one])
    train('recovery', False, 'other')
    with pytest.raises(ValueError, match='base models differ'):
        compare.summary([one])
