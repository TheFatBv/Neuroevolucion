"""Pure-Python SVG chart generation for neuroevolution experiments."""

from html import escape
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union


def _scale_points(
    xs: Sequence[float],
    ys: Sequence[float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    plot_left: float,
    plot_top: float,
    plot_width: float,
    plot_height: float,
) -> List[Tuple[float, float]]:
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else 1.0
    points: List[Tuple[float, float]] = []
    for x, y in zip(xs, ys):
        px = plot_left + ((x - x_min) / x_span) * plot_width
        py = plot_top + plot_height - ((y - y_min) / y_span) * plot_height
        points.append((px, py))
    return points


def _polyline_str(points: Sequence[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> List[float]:
    if vmax <= vmin:
        return [vmin]
    step = (vmax - vmin) / count
    return [vmin + i * step for i in range(count + 1)]


def save_line_chart_svg(
    series: Sequence[Tuple[str, Sequence[float], Sequence[float], str]],
    title: str,
    xlabel: str,
    ylabel: str,
    out_path: Union[str, Path],
    width: int = 760,
    height: int = 440,
) -> Path:
    """Render a multi-series line chart as a crisp standalone SVG file.

    Each entry in ``series`` is ``(label, xs, ys, hex_color)``.
    """
    if not series:
        raise ValueError("series must contain at least one curve.")

    all_x = [x for _, xs, _, _ in series for x in xs]
    all_y = [y for _, _, ys, _ in series for y in ys]
    if not all_x or not all_y:
        raise ValueError("series coordinates must not be empty.")

    x_min, x_max = min(all_x), max(all_x)
    y_min_raw, y_max_raw = min(all_y), max(all_y)
    pad = max(1.0, (y_max_raw - y_min_raw) * 0.08)
    y_min = max(0.0, y_min_raw - pad) if y_min_raw >= 0 else y_min_raw - pad
    y_max = y_max_raw + pad

    left, top, right, bottom = 78.0, 56.0, 32.0, 58.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Segoe UI,Arial,sans-serif;">',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" font-size="16" font-weight="600" fill="#1f2937">{escape(title)}</text>',
    ]

    # Grid and Y ticks
    for tick in _nice_ticks(y_min, y_max, 5):
        py = top + plot_h - ((tick - y_min) / (y_max - y_min or 1.0)) * plot_h
        lines.append(
            f'<line x1="{left:.1f}" y1="{py:.1f}" x2="{left + plot_w:.1f}" y2="{py:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left - 10:.1f}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{tick:.0f}</text>'
        )

    # Grid and X ticks
    for tick in _nice_ticks(x_min, x_max, 5):
        px = left + ((tick - x_min) / (x_max - x_min or 1.0)) * plot_w
        lines.append(
            f'<line x1="{px:.1f}" y1="{top:.1f}" x2="{px:.1f}" y2="{top + plot_h:.1f}" '
            'stroke="#f3f4f6" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{px:.1f}" y="{top + plot_h + 18:.1f}" text-anchor="middle" font-size="11" fill="#4b5563">{tick:.0f}</text>'
        )

    # Axes
    lines.append(
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        'fill="none" stroke="#9ca3af" stroke-width="1.2"/>'
    )

    # Axis labels
    lines.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 14:.1f}" text-anchor="middle" '
        f'font-size="12" fill="#374151">{escape(xlabel)}</text>'
    )
    lines.append(
        f'<text x="20" y="{top + plot_h / 2:.1f}" text-anchor="middle" font-size="12" '
        f'fill="#374151" transform="rotate(-90 20 {top + plot_h / 2:.1f})">{escape(ylabel)}</text>'
    )

    # Data series
    for label, xs, ys, color in series:
        pts = _scale_points(xs, ys, x_min, x_max, y_min, y_max, left, top, plot_w, plot_h)
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{_polyline_str(pts)}"/>'
        )

    # Legend (top-left inside plot)
    legend_x = left + 14
    legend_y = top + 14
    legend_h = 16 + 22 * len(series)
    lines.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="215" height="{legend_h}" rx="6" '
        'fill="#ffffff" fill-opacity="0.92" stroke="#d1d5db"/>'
    )
    for idx, (label, _, _, color) in enumerate(series):
        ly = legend_y + 20 + idx * 22
        lines.append(
            f'<line x1="{legend_x + 12}" y1="{ly - 4}" x2="{legend_x + 34}" y2="{ly - 4}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{legend_x + 42}" y="{ly}" font-size="12" fill="#111827">{escape(label)}</text>'
        )

    lines.append("</svg>")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def save_bar_comparison_svg(
    categories: Sequence[str],
    values: Sequence[float],
    colors: Sequence[str],
    title: str,
    ylabel: str,
    out_path: Union[str, Path],
    width: int = 640,
    height: int = 400,
) -> Path:
    """Render a categorical bar comparison chart as SVG."""
    if not categories or len(categories) != len(values) or len(categories) != len(colors):
        raise ValueError("categories, values, and colors must have equal non-empty length.")

    y_max = max(max(values) * 1.15, 1.0)
    left, top, right, bottom = 78.0, 56.0, 32.0, 60.0
    plot_w = width - left - right
    plot_h = height - top - bottom

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Segoe UI,Arial,sans-serif;">',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" font-size="16" font-weight="600" fill="#1f2937">{escape(title)}</text>',
    ]

    for tick in _nice_ticks(0.0, y_max, 5):
        py = top + plot_h - (tick / y_max) * plot_h
        lines.append(
            f'<line x1="{left:.1f}" y1="{py:.1f}" x2="{left + plot_w:.1f}" y2="{py:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left - 10:.1f}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{tick:.0f}</text>'
        )

    lines.append(
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{plot_w:.1f}" height="{plot_h:.1f}" '
        'fill="none" stroke="#9ca3af" stroke-width="1.2"/>'
    )
    lines.append(
        f'<text x="20" y="{top + plot_h / 2:.1f}" text-anchor="middle" font-size="12" '
        f'fill="#374151" transform="rotate(-90 20 {top + plot_h / 2:.1f})">{escape(ylabel)}</text>'
    )

    slot_w = plot_w / len(categories)
    bar_w = min(90.0, slot_w * 0.55)
    for idx, (cat, val, color) in enumerate(zip(categories, values, colors)):
        bar_h = (max(0.0, val) / y_max) * plot_h
        bx = left + idx * slot_w + (slot_w - bar_w) / 2.0
        by = top + plot_h - bar_h
        lines.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="4" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#111827">{val:.1f}</text>'
        )
        lines.append(
            f'<text x="{bx + bar_w / 2:.1f}" y="{top + plot_h + 22:.1f}" text-anchor="middle" font-size="12" fill="#374151">{escape(cat)}</text>'
        )

    lines.append("</svg>")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target
