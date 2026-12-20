"""Script-versus-human pouring test: `python -m egoalign.pour --help`."""

import argparse
import collections
import pathlib

import numpy as np

from egoalign.pour import demos
from egoalign.pour import motion
from egoalign.pour import scene


def _loader(source):
    """Maps a source name or EgoDex file to its motion function."""
    if source == 'two-stage':
        return motion.two_stage
    return lambda stretch: motion.from_egodex(source, slowdown=stretch)


def _convert(args):
    """Applies the same speed limit and check to every source."""
    names = [pathlib.Path(source).stem for source in args.sources]
    if len(set(names)) < len(names):
        raise SystemExit('sources need different file names')
    start = demos.start_joints()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, source in zip(names, args.sources):
        out = args.out / f'{name}.npy'
        out.unlink(missing_ok=True)  # A rejected source must not linger.
        try:
            poses, report = demos.prepare(_loader(source), start)
        except (OSError, KeyError, ValueError) as e:
            print(f'{name}: rejected, {e}', flush=True)
            continue
        np.save(out, poses)
        print(f'{name}: accepted, {report}', flush=True)


def _load(paths):
    return [np.load(path) for path in paths]


def _baseline(args):
    start, motions = demos.start_joints(), _load(args.motions)
    for name in ('blind', 'oracle'):
        outcomes = [demos.reference(motions[i % len(motions)], args.seed + i,
                                    scene.CUPS[args.cup], start,
                                    name == 'oracle')
                    for i in range(args.episodes)]
        print(f'{args.cup} cup, {name}: '
              f'{outcomes.count(demos.POURED)}/{len(outcomes)} '
              f'{dict(collections.Counter(outcomes))}', flush=True)


def main():
    """Parses arguments and runs the chosen subcommand."""
    parser = argparse.ArgumentParser(prog='python -m egoalign.pour')
    sub = parser.add_subparsers(required=True)

    convert = sub.add_parser('convert', help='check pour motions')
    convert.add_argument('sources', nargs='+',
                         help='"two-stage" and/or EgoDex .hdf5 files')
    convert.add_argument('--out', type=pathlib.Path, required=True)
    convert.set_defaults(func=_convert)

    base = sub.add_parser('baseline', help='score blind and oracle replays')
    base.add_argument('motions', nargs='+', help='.npy from `convert`')
    base.add_argument('--episodes', type=int, default=100)
    base.add_argument('--seed', type=int, default=5000)
    base.add_argument('--cup', choices=scene.CUPS, default='train')
    base.set_defaults(func=_baseline)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
