"""Command line entry point; see `egoalign --help`."""

import argparse
import collections
import functools
import json
import math
import pathlib

from egoalign import align
from egoalign import arms
from egoalign import augment
from egoalign import compare
from egoalign import export
from egoalign import mix
from egoalign import pipeline
from egoalign import register
from egoalign import report
from egoalign import validate


def _share(text):
    """Parses a share between 0 and 1."""
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f'{text} is not between 0 and 1')
    return value


def _positive(text):
    """Parses a whole number of at least 1."""
    if int(text) < 1:
        raise argparse.ArgumentTypeError(f'{text} is below 1')
    return int(text)


def _positive_float(text):
    """Parses a number above 0."""
    if float(text) <= 0:
        raise argparse.ArgumentTypeError(f'{text} is not above 0')
    return float(text)


def _clean_errors(func):
    """Makes a command report an unsuitable demo without a traceback."""
    @functools.wraps(func)
    def wrapped(args):
        try:
            func(args)
        except ValueError as e:
            raise SystemExit(f'rejected: {e}') from e
    return wrapped


def _process(args):
    encoder = None if args.no_embed else align.Encoder()
    extrinsics = None
    if args.marker_xy is not None:
        extrinsics = register.register_video(args.video, args.fov,
                                             args.marker_xy, args.marker_size)
    result = pipeline.process(
        args.video, encoder,
        camera_rpy=tuple(math.radians(d) for d in args.camera_rpy),
        fov_deg=args.fov, extrinsics=extrinsics, hand_size_m=args.hand_size)
    summary = result.summary()
    if result.accepted:
        out = args.out / f'{pathlib.Path(args.video).stem}.npz'
        summary['episode'] = str(export.save_episode(out, result,
                                                     args.instruction))
    print(json.dumps(summary, indent=2))


@_clean_errors
def _augment(args):
    traj, scene, instruction = export.load_trajectory(args.episode[0])
    extra = [export.load_trajectory(path)[0] for path in args.episode[1:]]
    if 'cam_rot' not in scene:
        raise SystemExit('episode has no camera registration; re-run '
                         '`egoalign process` with --marker-xy')
    scene['robot'] = args.robot
    scene['visuals'] = 'train' if args.randomize_visuals else None
    stem = pathlib.Path(args.episode[0]).stem
    tally = collections.Counter()
    episodes = mix.episodes(traj, args.episodes, scene, args.radius, args.seed,
                            args.size, args.planner, args.recoveries,
                            args.varied, tally, args.teleop, extra)
    count = 0
    for count, (kind, mug_xy, rollout) in enumerate(episodes, 1):
        out = export.save_rollout(args.out / f'{stem}_{count:03d}.npz',
                                  rollout, instruction, traj.fps,
                                  robot=args.robot, kind=kind)
        print(f'{out}  {kind}, mug at {mug_xy.round(3).tolist()}')
    print(f'{count}/{args.episodes} successful episodes')
    for region in augment.REGIONS:
        print(f'  mug {region}: kept {tally[region, True]}, '
              f'dropped {tally[region, False]}')
    if count < args.episodes:
        raise SystemExit('too few episodes')
    thin = augment.thin_regions(tally, args.min_region)
    if thin:
        raise SystemExit(
            f'kept under {args.min_region:.0%} of mugs in: {", ".join(thin)}; '
            'training would barely see them. Shrink --radius here and in the '
            'test, or accept the gap with --min-region 0')


def _egodex(args):
    from egoalign import egodex  # pylint: disable=import-outside-toplevel
    try:
        traj, scene = egodex.load_pick(args.episode, args.hand, args.slowdown)
    except ValueError as e:
        raise SystemExit(f'rejected: {e}') from e
    verdict = validate.validate(traj)
    if not verdict.valid:
        raise SystemExit(f'rejected: {verdict.reason} at {verdict.frame}')
    print(f'wrote {export.save_demo(args.out, traj, scene, args.instruction)}')


def _rate(flags):
    return report.wilson(sum(flags) / len(flags), len(flags))


@_clean_errors
def _baseline(args):
    from egoalign import baseline  # pylint: disable=import-outside-toplevel
    from egoalign import env  # pylint: disable=import-outside-toplevel
    names = ('blind', 'oracle', 'hover') + (('no reaction',) * args.disturb)
    scores, stages = {}, {}
    with env.PickMugEnv(args.demo, radius=args.radius,
                        size=64, robot=args.robot,
                        disturb=args.disturb) as pick:
        for name in names:
            results = baseline.score(pick, args.episodes, args.seed,
                                     name != 'blind', name != 'no reaction',
                                     name == 'hover')
            stages[name] = {s: [r[s] for r in results] for s in env.STAGES}
            scores[name] = stages[name]['lifted']
            print(f'{name}: ' + ', '.join(f'{s} {_rate(f)}' for s, f
                                          in stages[name].items()), flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(
            {'seed': args.seed, 'robot': args.robot, 'radius': pick.radius,
             'disturb': args.disturb, 'scores': scores, 'stages': stages}))
    if sum(scores['oracle']) < args.min_oracle * len(scores['oracle']):
        raise SystemExit(f'oracle is below {args.min_oracle:.0%}: this demo '
                         'and arm are not ready to train on')


def _report(args):
    normal, disturbed = args.normal, args.disturbed
    radius = (arms.ARMS[args.robot].radius if args.radius is None
              else args.radius)
    try:
        if args.arm:
            normal, disturbed = (
                list(compare.find(args.normal, args.arm, disturb).values())
                for disturb in (False, True))
            if not normal:
                raise ValueError(f'no {args.arm} results in these folders')
        page = report.build(normal, disturbed, args.baselines,
                            args.seed, radius, args.title, args.target,
                            args.robot, args.arm in (None, 'recovery'))
    except (ValueError, KeyError) as e:
        raise SystemExit(f'cannot read results: {e!r}') from e
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding='utf-8')
    print(f'wrote {args.out}')


def _compare(args):
    try:
        print(compare.summary(args.folders, *args.arms))
    except (ValueError, KeyError) as e:
        raise SystemExit(f'cannot compare: {e}') from e


def _marker(args):
    path = register.write_marker(args.out, args.id)
    print(f'wrote {path}; print it, then measure the black square')


def _serve(args):
    import uvicorn  # pylint: disable=import-outside-toplevel
    uvicorn.run('egoalign.api:app', host=args.host, port=args.port)


def main(argv=None):
    """Parses arguments and runs the chosen subcommand."""
    parser = argparse.ArgumentParser(prog='egoalign')
    sub = parser.add_subparsers(required=True)

    proc = sub.add_parser('process', help='turn one video into an episode')
    proc.add_argument('video')
    proc.add_argument('--instruction', required=True)
    proc.add_argument('--out', type=pathlib.Path, default='egoalign_data')
    proc.add_argument('--camera-rpy', type=float, nargs=3, default=(0, 0, 0),
                      metavar=('ROLL', 'PITCH', 'YAW'),
                      help='camera tilt from canonical view [deg]')
    proc.add_argument('--fov', type=float, default=65.0,
                      help='horizontal field of view [deg]')
    proc.add_argument('--marker-xy', type=float, nargs=2, metavar=('X', 'Y'),
                      help='ArUco marker centre in robot frame [m]; enables '
                      'absolute placement')
    proc.add_argument('--marker-size', type=float, default=0.1,
                      help='printed marker side length [m]')
    proc.add_argument('--hand-size', type=_positive_float,
                      help='your wrist crease to middle knuckle length [m], '
                      'measured once with a ruler; cuts depth error')
    proc.add_argument('--no-embed', action='store_true',
                      help='skip CLIP embeddings')
    proc.set_defaults(func=_process)

    aug = sub.add_parser('augment',
                         help='render sim robot episodes from a demo')
    aug.add_argument('episode', nargs='+',
                     help='.npz from `process` with --marker-xy, or `egodex`; '
                     'more demos share the clean episodes (hover planner), '
                     'all seen from the first one\'s camera')
    aug.add_argument('--episodes', type=int, default=50)
    aug.add_argument('--recoveries', type=float, default=0.0,
                     help='share of picks that start just after a mistake, 0-1')
    aug.add_argument('--varied', type=float, default=0.0,
                     help='share of ordinary picks that start from varied arm '
                     'poses, 0-1; see docs/recovery.md')
    aug.add_argument('--teleop', type=float, default=0.0,
                     help='share of scripted stand-in teleop picks, 0-1; '
                     'see cloud/run_teleop_compare.sh')
    aug.add_argument('--planner', choices=('ramp', 'hover'), default='ramp',
                     help='clean episodes: shift the demo gradually, or move '
                     'above the mug first, which reaches more positions')
    aug.add_argument('--size', type=int, default=256, help='image size [px]')
    aug.add_argument('--seed', type=int, default=0)
    aug.add_argument('--out', type=pathlib.Path, default='rollouts')
    aug.add_argument('--min-region', type=_share, default=0.5,
                     help='fail if the near, middle or far mugs keep a '
                     'smaller share of attempts; 0 accepts any gap')
    aug.add_argument('--randomize-visuals', action='store_true',
                     help='vary lights, colours, textures, camera pose and '
                     'distractors per episode, for sim-to-real transfer')
    aug.set_defaults(func=_augment)

    ego = sub.add_parser('egodex', help='turn an EgoDex episode into a demo')
    ego.add_argument('episode', help='EgoDex .hdf5 file')
    ego.add_argument('--instruction', required=True)
    ego.add_argument('--hand', choices=('left', 'right'), default='right')
    ego.add_argument('--slowdown', type=float, default=2.0,
                     help='time stretch, to respect robot joint speeds')
    ego.add_argument('--out', type=pathlib.Path, default='demo.npz')
    ego.set_defaults(func=_egodex)

    base = sub.add_parser('baseline',
                          help='score blind and oracle replays of a demo')
    base.add_argument('demo', help='.npz from `process` or `egodex`')
    base.add_argument('--episodes', type=_positive, default=20)
    base.add_argument('--seed', type=int, default=1000,
                      help='first episode seed; matches lerobot-eval')
    base.add_argument('--min-oracle', type=_share, default=0.0,
                      help='fail if the oracle succeeds less often (0 to 1)')
    base.add_argument('--disturb', action='store_true',
                      help='nudge the mug, arm or gripper in every episode')
    base.add_argument('--json', type=pathlib.Path,
                      help='also write the scores, for `report`')
    base.set_defaults(func=_baseline)

    rep = sub.add_parser('report', help='write an HTML readiness report')
    rep.add_argument('normal', type=pathlib.Path, nargs='+',
                     help='lerobot-eval eval_info.json, one per training seed; '
                     'with --arm, result folders of cloud/run_recovery.sh')
    rep.add_argument('--arm',
                     help='find this training set\'s results in the folders')
    rep.add_argument('--disturbed', type=pathlib.Path, nargs='+', default=[],
                     help='the same for the disturbed test')
    rep.add_argument('--baselines', type=pathlib.Path, nargs='+', default=[],
                     help='files from `baseline --json`')
    rep.add_argument('--seed', type=int, required=True,
                     help='first episode seed given to lerobot-eval')
    rep.add_argument('--target', type=float, default=0.95,
                     help='success rate needed per task, 0-1')
    rep.add_argument('--title', default='Policy readiness report')
    rep.add_argument('--out', type=pathlib.Path, default='report.html')
    rep.set_defaults(func=_report)

    for command in (aug, base, rep):
        command.add_argument('--radius', type=float,
                             help="max mug offset from the demo [m]; default "
                             "is the arm's")
        command.add_argument('--robot', choices=arms.ARMS, default='panda',
                             help='arm to simulate; mounts, limits and what '
                             'is not checked are in docs/robots.md')

    comp = sub.add_parser(
        'compare', help='compare two training sets, paired by position')
    comp.add_argument('folders', type=pathlib.Path, nargs='+',
                      help='WORK folders of cloud/run_recovery.sh')
    comp.add_argument('--arms', nargs=2,
                      default=('clean', 'recovery'), metavar=('BASE', 'OTHER'),
                      help='training sets to compare, as OTHER minus BASE')
    comp.set_defaults(func=_compare)

    marker = sub.add_parser('marker', help='write a printable ArUco marker')
    marker.add_argument('out', nargs='?', type=pathlib.Path,
                        default='marker.png')
    marker.add_argument('--id', type=int, default=0, choices=range(50),
                        metavar='0-49')
    marker.set_defaults(func=_marker)

    serve = sub.add_parser('serve', help='run the upload API')
    serve.add_argument('--host', default='127.0.0.1')
    serve.add_argument('--port', type=int, default=8000)
    serve.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    if getattr(args, 'marker_size', 1) <= 0:
        parser.error('--marker-size must be positive')
    if getattr(args, 'slowdown', 1) <= 0:
        parser.error('--slowdown must be positive')
    shares = [getattr(args, name, 0)
              for name in ('recoveries', 'varied', 'teleop')]
    if min(shares) < 0 or sum(shares) > 1:
        parser.error('--recoveries, --varied and --teleop must be 0 to 1 in '
                     'total')
    if not 0 < getattr(args, 'target', 0.5) < 1:
        parser.error('--target must be between 0 and 1')
    args.func(args)


if __name__ == '__main__':
    main()
