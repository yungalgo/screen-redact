"""Column-aware recursive XY-cut reading order for multi-pane desktops.

Why this matters:
    Naive top-to-bottom sorting interleaves left and right IDE/terminal panes
    every line (`left_1, right_1, left_2, right_2`), destroying label-value
    and multi-line block context (like PEM keys or addresses in one pane).
    Recursive XY-cut finds clean vertical pane gutters and horizontal window
    breaks so each pane/popup is serialized contiguously in reading order.
"""

from __future__ import annotations

from collections.abc import Sequence

from .types import OcrLine, Region


def _find_widest_gap(
    intervals: list[tuple[int, int]],
    min_gap: int,
) -> float | None:
    """Find the midpoint of the widest empty gap strictly separating nonempty sets."""
    if len(intervals) < 2:
        return None
    ordered = sorted(intervals)
    cur_end = ordered[0][1]
    best_gap = min_gap - 1
    best_mid: float | None = None
    for start, end in ordered[1:]:
        gap = start - cur_end
        if gap > best_gap:
            best_gap = gap
            best_mid = (cur_end + start) * 0.5
        cur_end = max(cur_end, end)
    return best_mid


def _xy_cut_indices(
    indices: list[int],
    regions: Sequence[Region],
    *,
    min_x_gap: int,
    min_y_gap: int,
    prefer_x: bool,
    depth: int = 0,
) -> list[int]:
    if len(indices) <= 1 or depth >= 16:
        return indices

    x_intervals = [(regions[i].x, regions[i].right) for i in indices]
    y_intervals = [(regions[i].y, regions[i].bottom) for i in indices]

    x_split = _find_widest_gap(x_intervals, min_x_gap)
    y_split = _find_widest_gap(y_intervals, min_y_gap)

    # Decide cut axis: split tall multi-pane columns vertically first if there is a wide gutter,
    # otherwise split horizontally across distinct bands/windows.
    cut_axis: str | None = None
    if prefer_x and x_split is not None:
        cut_axis = "x"
    elif y_split is not None:
        cut_axis = "y"
    elif x_split is not None:
        cut_axis = "x"

    if cut_axis == "x" and x_split is not None:
        left = [i for i in indices if regions[i].cx < x_split]
        right = [i for i in indices if regions[i].cx >= x_split]
        if left and right:
            return _xy_cut_indices(
                left, regions, min_x_gap=min_x_gap, min_y_gap=min_y_gap, prefer_x=False, depth=depth + 1
            ) + _xy_cut_indices(
                right, regions, min_x_gap=min_x_gap, min_y_gap=min_y_gap, prefer_x=False, depth=depth + 1
            )

    if cut_axis == "y" and y_split is not None:
        top = [i for i in indices if regions[i].cy < y_split]
        bottom = [i for i in indices if regions[i].cy >= y_split]
        if top and bottom:
            return _xy_cut_indices(
                top, regions, min_x_gap=min_x_gap, min_y_gap=min_y_gap, prefer_x=True, depth=depth + 1
            ) + _xy_cut_indices(
                bottom, regions, min_x_gap=min_x_gap, min_y_gap=min_y_gap, prefer_x=True, depth=depth + 1
            )

    # Leaf cluster: group into visual rows (same horizontal band) then left-to-right.
    median_h = sorted(regions[i].h for i in indices)[len(indices) // 2]
    row_tol = max(6, int(median_h * 0.6))

    by_y = sorted(indices, key=lambda i: (regions[i].cy, regions[i].x))
    rows: list[list[int]] = []
    row_cy: list[float] = []
    for idx in by_y:
        cy = regions[idx].cy
        if rows and abs(cy - row_cy[-1]) <= row_tol:
            rows[-1].append(idx)
            row_cy[-1] = sum(regions[j].cy for j in rows[-1]) / len(rows[-1])
        else:
            rows.append([idx])
            row_cy.append(cy)

    out: list[int] = []
    for row in rows:
        row.sort(key=lambda i: regions[i].x)
        out.extend(row)
    return out


def order_regions(
    regions: Sequence[Region],
    screen_w: int,
    screen_h: int,
) -> list[int]:
    """Return permutation indices placing regions in column-aware XY-cut reading order."""
    if len(regions) <= 1:
        return list(range(len(regions)))

    # Exclude thin top/bottom system chrome (menu bar / dock) from blocking vertical pane splits!
    # A full-width macOS menu bar at y < 4% would otherwise span both panes and hide the center gutter.
    top_bar_y = max(36, int(screen_h * 0.04))
    bot_bar_y = screen_h - max(36, int(screen_h * 0.04))

    top_bar: list[int] = []
    body: list[int] = []
    bot_bar: list[int] = []

    for i, r in enumerate(regions):
        if r.bottom <= top_bar_y:
            top_bar.append(i)
        elif r.y >= bot_bar_y:
            bot_bar.append(i)
        else:
            body.append(i)

    top_bar.sort(key=lambda i: (regions[i].y, regions[i].x))
    bot_bar.sort(key=lambda i: (regions[i].y, regions[i].x))

    # A vertical gutter >= 3.5% of screen width (~90px at 2560p, ~67px at 1920p) splits panes;
    # a horizontal break >= 4.5% of screen height (~65px at 1440p) splits vertical panels/popups.
    min_x_gap = max(48, int(screen_w * 0.035))
    min_y_gap = max(36, int(screen_h * 0.045))

    ordered_body = _xy_cut_indices(
        body,
        regions,
        min_x_gap=min_x_gap,
        min_y_gap=min_y_gap,
        prefer_x=True,
    )
    return top_bar + ordered_body + bot_bar


def order_lines(lines: Sequence[OcrLine], screen_w: int, screen_h: int) -> list[OcrLine]:
    """Return a new list of OcrLines in column-aware XY-cut reading order."""
    order = order_regions([ln.region for ln in lines], screen_w, screen_h)
    return [lines[i] for i in order]
