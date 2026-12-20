"""Draws the varied-starts results chart as SVG and PNG, wide and square.

Usage: python draw_chart.py [OUT_DIR]. The PNGs need Chrome (or set CHROME)
and the Bahnschrift font, which ships with Windows.
"""

import os
import pathlib
import subprocess
import sys
import tempfile
from xml.sax import saxutils

INK, SUN, PAPER = '#14213d', '#ffc22e', '#fffaf0'
MUTED, GRID, SOFT = '#8ea3cc', '#2b406f', '#c9d5ee'
CHROME = os.environ.get(
    'CHROME', 'C:/Program Files/Google/Chrome/Application/chrome.exe')
AXIS_MAX = 50
# Label, disturbed runs [%], normal runs [%], bar colour.
ROWS = [
    (('Every example starts', 'the same way'), (5, 3, 7), (73, 75, 83), MUTED),
    (('Half start from', 'varied arm poses'), (33, 34, 35), (84, 84, 83), SUN),
    (('Half start just', 'after a mistake'), (44, 40, 39), (88, 88, 89), SUN),
]
TITLE = ('Don\u2019t start every example', 'from the same pose')
ASK = ('Robot models trained on 50 simulated examples. Success when',
       'the cup is moved, the arm is pushed or the grip opens mid-task.')
ASK_SQUARE = ('Robot models trained on 50 simulated examples.',
              'Success when the cup is moved, the arm is pushed',
              'or the grip opens mid-task.')
KEY = 'One training run. Bars show the average.'
CLOSE = '34% and 41% are too close to call:'
GAP = 'gap +7.0 points, uncertainty \u22121.7 to +15.7.'
FOOTER = ('Simulation only. SmolVLA, one demo, three training runs,',
          '100 attempts per test.')


def mean(runs):
    """Average as a whole percentage."""
    return round(sum(runs) / len(runs))


def text(x, y, size, lines, fill=PAPER, weight=700, anchor='start', lead=1.15):
    """Lines of text, first baseline at `y`, haloed to clear the grid."""
    lines = (lines,) if isinstance(lines, str) else lines
    return ''.join(
        f'<text x="{x}" y="{y + i * size * lead:.1f}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" '
        f'stroke="{INK}" stroke-width="10" paint-order="stroke">'
        f'{saxutils.escape(line)}</text>' for i, line in enumerate(lines))


def dot(x, y, radius=9):
    """Marker for one training run."""
    return (f'<circle cx="{x:.1f}" cy="{y}" r="{radius}" fill="{PAPER}" '
            f'stroke="{INK}" stroke-width="3"/>')


def grid(x, top, bottom, scale, size):
    """Recessive axis: hairlines with round ticks below."""
    out = ''
    for tick in range(0, AXIS_MAX + 1, 10):
        at = x + tick * scale
        out += (f'<path d="M{at} {top}V{bottom}" stroke="{GRID}" '
                f'stroke-width="2"/>')
        out += text(at, bottom + size * 1.2, size, f'{tick}%', SOFT, 400,
                    'middle')
    return out


def bar(x, y, scale, height, runs, color, size):
    """A bar at the mean, a dot per run and the mean as a label."""
    width = mean(runs) * scale
    out = (f'<path d="M{x} {y - height / 2}h{width - 6}q6 0 6 6v{height - 12}'
           f'q0 6 -6 6h{6 - width}z" fill="{color}"/>')
    out += ''.join(dot(x + run * scale, y + 13 * (1 - i))
                   for i, run in enumerate(sorted(runs)))
    return out + text(x + max(runs) * scale + 42, y + size * 0.36, size,
                      f'{mean(runs)}%')


def wide():
    """1600x900: row labels on the left, normal test in a right column."""
    x, scale = 520, 15.0
    out = text(64, 106, 64, ' '.join(TITLE))
    out += text(64, 168, 38, ASK, SOFT, 400, lead=1.25)
    out += text(1536, 284, 36, 'Normal test', SOFT, 700, 'end')
    out += text(x, 284, 36, 'When something goes wrong', SOFT)
    out += grid(x, 306, 642, scale, 30)
    for i, (label, runs, normal, color) in enumerate(ROWS):
        y = 362 + i * 112
        out += text(64, y - 8, 40, label)
        out += bar(x, y, scale, 48, runs, color, 66)
        out += text(1536, y + 17, 48, f'{mean(normal)}%', SOFT, 400, 'end')
    out += dot(76, 737) + text(98, 749, 36, KEY, PAPER, 400)
    out += text(64, 800, 36, f'{CLOSE} {GAP}', PAPER)
    out += text(64, 862, 34, ' '.join(FOOTER), SOFT, 400)
    return svg(1600, 900, out)


def square():
    """1080x1080: row labels above the bars."""
    x, scale = 54, 16.6
    out = text(x, 112, 74, TITLE, lead=1.1)
    out += text(x, 256, 36, ASK_SQUARE, SOFT, 400, lead=1.2)
    out += grid(x, 384, 780, scale, 28)
    for i, (label, runs, normal, color) in enumerate(ROWS):
        y = 424 + i * 132
        out += text(x + 12, y, 37, ' '.join(label))
        out += text(1026, y, 33, f'Normal test: {mean(normal)}%', SOFT, 400,
                    'end')
        out += bar(x, y + 46, scale, 46, runs, color, 60)
    out += dot(66, 862) + text(88, 874, 34, KEY, PAPER, 400)
    out += text(x, 924, 34, (CLOSE, GAP), PAPER)
    out += text(x, 1014, 32, FOOTER, SOFT, 400, lead=1.2)
    return svg(1080, 1080, out)


def svg(width, height, body):
    """Wraps the drawing on its own solid background."""
    alt = '; '.join(f"{' '.join(label)}: {mean(runs)}%"
                    for label, runs, _, _ in ROWS)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
            'font-family="Bahnschrift, \'DIN Alternate\', \'Arial Narrow\', '
            f'sans-serif"><title>{alt}</title>'
            f'<rect width="{width}" height="{height}" fill="{INK}"/>'
            f'{body}</svg>\n')


def main():
    """Writes both layouts."""
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                       pathlib.Path(__file__).parent).resolve()
    assert [mean(r[1]) for r in ROWS] == [5, 34, 41]
    assert [mean(r[2]) for r in ROWS] == [77, 84, 88]
    for name, size, drawing in (('varied_starts', '1600,900', wide()),
                                ('varied_starts_square', '1080,1080',
                                 square())):
        path = out / f'{name}.svg'
        path.write_text(drawing, encoding='utf-8', newline='\n')
        with tempfile.TemporaryDirectory(
                ignore_cleanup_errors=True) as profile:
            subprocess.run(
                [CHROME, '--headless=new', f'--user-data-dir={profile}',
                 '--hide-scrollbars', '--force-device-scale-factor=1',
                 f'--window-size={size}', f'--screenshot={out / name}.png',
                 path.as_uri()], check=True, capture_output=True, timeout=120)


if __name__ == '__main__':
    main()
