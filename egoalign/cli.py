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
from egoalign import export
from egoalign import pipeline
from egoalign import register
from egoalign import validate


def _share(text):
    """Parses a share between 0 and 1."""
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f'{text} is not between 0 and 1')
    return value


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
        fov_deg=args.fov, extrinsics=extrinsics)
    report = result.summary()
    if result.accepted:
        out = args.out / f'{pathlib.Path(args.video).stem}.npz'
        report['episode'] = str(export.save_episode(out, result,
                                                    args.instruction))
    print(json.dumps(report, indent=2))


@_clean_errors
def _augment(args):
    traj, scene, instruction = export.load_trajectory(args.episode)
    if 'cam_rot' not in scene:
        raise SystemExit('episode has no camera registration; re-run '
                         '`egoalign process` with --marker-xy')
    scene['robot'] = args.robot
    stem = pathlib.Path(args.episode).stem
    tally = collections.Counter()
    episodes = augment.generate(traj, args.episodes, scene_kwargs=scene,
                                radius=args.radius, seed=args.seed,
                                width=args.size, height=args.size, tally=tally)
    count = 0
    for count, (mug_xy, rollout) in enumerate(episodes, 1):
        out = export.save_rollout(args.out / f'{stem}_{count:03d}.npz',
                                  rollout, instruction, traj.fps, args.robot)
        print(f'{out}  mug at {mug_xy.round(3).tolist()}')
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


@_clean_errors
def _baseline(args):
    from egoalign import baseline  # pylint: disable=import-outside-toplevel
    from egoalign import env  # pylint: disable=import-outside-toplevel
    with env.PickMugEnv(args.demo, radius=args.radius,
                        robot=args.robot) as pick:
        for name in ('blind', 'oracle'):
            wins = baseline.score(pick, args.episodes, args.seed,
                                  name == 'oracle')
            print(f'{name}: {sum(wins)}/{len(wins)}')
    if sum(wins) < args.min_oracle * len(wins):
        raise SystemExit(f'oracle is below {args.min_oracle:.0%}: this demo '
                         'and arm are not ready to train on')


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
    proc.add_argument('--no-embed', action='store_true',
                      help='skip CLIP embeddings')
    proc.set_defaults(func=_process)

    aug = sub.add_parser('augment',
                         help='render sim robot episodes from a demo')
    aug.add_argument('episode', help='.npz from `process` with --marker-xy')
    aug.add_argument('--episodes', type=int, default=50)
    aug.add_argument('--size', type=int, default=256, help='image size [px]')
    aug.add_argument('--seed', type=int, default=0)
    aug.add_argument('--out', type=pathlib.Path, default='rollouts')
    aug.add_argument('--min-region', type=_share, default=0.5,
                     help='fail if the near, middle or far mugs keep a '
                     'smaller share of attempts; 0 accepts any gap')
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
    base.add_argument('--episodes', type=int, default=20)
    base.add_argument('--seed', type=int, default=1000,
                      help='first episode seed; matches lerobot-eval')
    base.add_argument('--min-oracle', type=_share, default=0.0,
                      help='fail if the oracle succeeds less often (0 to 1)')
    base.set_defaults(func=_baseline)

    for command in (aug, base):
        command.add_argument('--radius', type=float,
                             help="max mug offset from the demo [m]; default "
                             "is the arm's")
        command.add_argument('--robot', choices=arms.ARMS, default='panda',
                             help='arm to simulate; mounts, limits and what '
                             'is not checked are in docs/robots.md')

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
    args.func(args)


if __name__ == '__main__':
    main()
