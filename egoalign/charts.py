"""SVG charts for `egoalign.report`. Colours come from its CSS classes."""

import html


def _tip(text):
    return f'tabindex="0" data-tip="{html.escape(text, quote=True)}"'


def _svg(width, height, label, body):
    return (f'<svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{html.escape(label, quote=True)}">{"".join(body)}'
            '</svg>')


def _cm(metres):
    return f'{metres * 100:+.0f}' if metres else '0'


def intervals(rows, target):
    """Dot and 95% interval per row.

    Args:
        rows: (label, `report.Rate`, is_policy) tuples.
        target: Rate to mark with a dashed line.
    """
    left, right, step = 152, 418, 38
    height = step * len(rows) + 46

    def x(rate):
        return left + (right - left) * rate

    base = height - 34
    body = []
    for tick in (0, 0.25, 0.5, 0.75, 1):
        body.append(f'<line class="grid" x1="{x(tick)}" x2="{x(tick)}" y1="8" '
                    f'y2="{base}"/><text class="tick" x="{x(tick)}" '
                    f'y="{base + 16}" text-anchor="middle">{tick:.0%}</text>')
    body.append(f'<line class="target" x1="{x(target):.1f}" '
                f'x2="{x(target):.1f}" y1="8" y2="{base}"/>')
    for i, (label, rate, is_policy) in enumerate(rows):
        y = 8 + step * (i + 0.5)
        kind = 'policy' if is_policy else 'reference'
        tip = (f'{label}: {rate.value:.0%}, 95% interval '
               f'{rate.low:.0%} to {rate.high:.0%}')
        body.append(
            f'<g class="{kind}" {_tip(tip)}>'
            f'<rect class="hit" x="0" y="{y - step / 2}" width="480" '
            f'height="{step}"/>'
            f'<text class="label" x="{left - 14}" y="{y + 4}" '
            f'text-anchor="end">{html.escape(label)}</text>'
            f'<line class="range" x1="{x(rate.low):.1f}" '
            f'x2="{x(rate.high):.1f}" y1="{y}" y2="{y}"/>'
            f'<circle class="dot" cx="{x(rate.value):.1f}" cy="{y}" r="6"/>'
            f'<text class="value" x="{right + 16}" y="{y + 4}">'
            f'{rate.value:.0%}</text></g>')
    return _svg(480, height, 'Success rates with 95% intervals', body)


def positions(offsets, shares, radius):
    """Map of cup positions, marked by the share of runs that succeeded."""
    size, pad = 330, 44

    def px(offset):  # Robot x points up the page, robot y to the left.
        scale = (size - pad - 14) / (2 * radius)
        return (pad + (radius - offset[1]) * scale,
                14 + (radius - offset[0]) * scale)

    lo, hi = px((-radius, radius)), px((radius, -radius))
    body = [f'<rect class="area" x="{lo[0]}" y="{hi[1]}" '
            f'width="{hi[0] - lo[0]}" height="{lo[1] - hi[1]}"/>']
    for value in (-radius, 0, radius):
        x, _ = px((0, value))
        _, y = px((value, 0))
        body.append(f'<text class="tick" x="{x}" y="{lo[1] + 16}" '
                    f'text-anchor="middle">{_cm(value)}</text>'
                    f'<text class="tick" x="{lo[0] - 8}" y="{y + 4}" '
                    f'text-anchor="end">{_cm(value)}</text>')
    for offset, share in zip(offsets, shares):
        x, y = px(offset)
        outcome = ('lifted' if share == 1 else
                   'failed' if share == 0 else 'mixed')
        tip = (f'{offset[0] * 100:+.1f} cm forward, {offset[1] * 100:+.1f} cm '
               f'left: {outcome}')
        if outcome == 'mixed':
            tip += f' ({share:.0%} of runs lifted it)'
        mark = (f'<path d="M{x - 4:.1f} {y - 4:.1f}l8 8m0-8l-8 8"/>'
                if outcome == 'failed' else
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5"/>')
        body.append(f'<g class="{outcome}" {_tip(tip)}><circle class="hit" '
                    f'cx="{x:.1f}" cy="{y:.1f}" r="11"/>{mark}</g>')
    return _svg(size, size, 'Map of cup positions by outcome', body)


def chain(series):
    """Chance of finishing several tasks in a row, with interval bands.

    Args:
        series: (name, line, low, high, css class) tuples; the three curves
            hold the chance of finishing 1, 2, ... tasks.
    """
    left, right, top, base = 46, 520, 12, 250
    longest = len(series[0][1])
    steps = range(1, longest + 1)

    def x(step):
        return left + (right - left) * (step - 1) / (longest - 1)

    def y(rate):
        return base - (base - top) * rate

    body = []
    for tick in (0, 0.25, 0.5, 0.75, 1):
        body.append(f'<line class="grid" x1="{left}" x2="{right}" '
                    f'y1="{y(tick)}" y2="{y(tick)}"/><text class="tick" '
                    f'x="{left - 8}" y="{y(tick) + 4}" text-anchor="end">'
                    f'{tick:.0%}</text>')
    for step in steps:
        body.append(f'<text class="tick" x="{x(step):.1f}" y="{base + 18}" '
                    f'text-anchor="middle">{step}</text>')
    body.append(f'<text class="tick" x="{(left + right) / 2}" y="{base + 38}" '
                'text-anchor="middle">tasks in a row</text>')
    for _, *curves, css in series:
        line, low, high = ([f'{x(k):.1f},{y(r):.1f}' for k, r in
                            zip(steps, curve)] for curve in curves)
        body.append(f'<g class="{css}"><polygon class="band" '
                    f'points="{" ".join(high + low[::-1])}"/>'
                    f'<polyline points="{" ".join(line)}"/></g>')
    for step in steps:
        tip = f'{step} in a row: ' + ', '.join(
            f'{name.lower()} {line[step - 1]:.1%}' for name, line, *_ in series)
        body.append(f'<rect class="hit" x="{x(step) - 25:.1f}" y="{top}" '
                    f'width="50" height="{base - top}" {_tip(tip)}/>')
    return _svg(540, base + 46, 'Chance of finishing tasks in a row', body)
