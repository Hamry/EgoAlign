"""Packs captured frames into the published MP4, GIF and PNG.

Rebuild from the repo root, in Git Bash (Windows, Chrome, Node 22+):
  python assets/src/render_sim.py .scratch/sim
  node assets/src/capture.mjs .scratch/frames
  python assets/src/encode.py .scratch/frames
  powershell -File assets/src/shrink.ps1 .scratch/frames/big.mp4 \\
      assets/egoalign.mp4
"""

import pathlib
import sys

import cv2
from PIL import Image

OUT = pathlib.Path(__file__).parents[1]
FPS, GIF_EVERY, GIF_SIZE = 30, 3, (720, 405)


def write_video(frames, path):
    """Writes an oversized H.264 video, to be compressed by shrink.ps1."""
    video = cv2.VideoWriter(str(path), cv2.CAP_MSMF,
                            cv2.VideoWriter_fourcc(*'avc1'), FPS, (1920, 1080))
    if not video.isOpened():
        raise SystemExit('no H.264 encoder available')
    for frame in frames:
        video.write(cv2.imread(str(frame)))
    video.release()


def shared_palette(images):
    """Builds one palette from sampled images, so colours don't flicker."""
    sampled = images[::6]
    sheet = Image.new('RGB', (GIF_SIZE[0], GIF_SIZE[1] * len(sampled)))
    for i, image in enumerate(sampled):
        sheet.paste(image, (0, i * GIF_SIZE[1]))
    return sheet.quantize(200)


def write_gif(frames, path):
    """Writes a small looping GIF from every GIF_EVERY-th frame."""
    small = [Image.open(p).convert('RGB').resize(GIF_SIZE, Image.LANCZOS)
             for p in frames[::GIF_EVERY]]
    palette = shared_palette(small)
    flat = [f.quantize(palette=palette, dither=Image.Dither.NONE)
            for f in small]
    flat[0].save(path, save_all=True, append_images=flat[1:],
                 duration=1000 * GIF_EVERY // FPS, loop=0, optimize=True)


def main():
    """Writes the GIF and PNG into assets/, and big.mp4 beside the frames."""
    if len(sys.argv) != 2:
        raise SystemExit('usage: python assets/src/encode.py FRAMES_DIR')
    source = pathlib.Path(sys.argv[1])
    frames = sorted(source.glob('f*.png'))
    if not frames:
        raise SystemExit(f'no frames in {source}; run capture.mjs first')
    write_video(frames, source / 'big.mp4')
    write_gif(frames, OUT / 'egoalign.gif')
    Image.open(source / 'still.png').convert('RGB').save(
        OUT / 'egoalign.png', optimize=True)


if __name__ == '__main__':
    main()
