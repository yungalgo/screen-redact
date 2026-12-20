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

from .types import CharSpan, OcrLine, Region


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


def merge_same_row_lines(
    lines: Sequence[OcrLine],
    *,
    max_gap_ratio: float = 1.15,
    min_y_overlap: float = 0.55,
) -> list[OcrLine]:
    """Rejoin adjacent same-row word detections (common on large browser fonts) into logical lines.

    Preserves exact per-character CharSpans (inserting a synthetic space span across the inter-word
    gap) so downstream floor rules (e.g. spaced 16-digit cards) and Ettin-32M see whole lines
    instead of newline-broken words, without merging across pane gutters or table columns.
    """
    if len(lines) <= 1:
        return list(lines)

    out: list[OcrLine] = []
    for nxt in lines:
        if not nxt.text:
            continue
        if out:
            prev = out[-1]
            pr, nr = prev.region, nxt.region
            min_h = min(pr.h, nr.h)
            max_h = max(pr.h, nr.h)
            iy = min(pr.bottom, nr.bottom) - max(pr.y, nr.y)
            gap = nr.x - pr.right
            same_row = (
                iy >= min_y_overlap * min_h
                and abs(pr.cy - nr.cy) <= 0.35 * max_h
                and -int(0.5 * max_h) <= gap <= int(max_gap_ratio * max_h)
                and nr.x >= pr.x
            )
            if same_row:
                merged_region = pr.include(nr)
                merged_text = f"{prev.text} {nxt.text}"
                n1, n2 = len(prev.text), len(nxt.text)
                merged_conf = (prev.confidence * n1 + nxt.confidence * n2) / max(1, n1 + n2)
                if (
                    prev.char_spans
                    and nxt.char_spans
                    and len(prev.char_spans) == n1
                    and len(nxt.char_spans) == n2
                ):
                    sx0 = min(pr.right, nr.x)
                    sx1 = max(sx0 + 1, nr.x)
                    merged_spans = (
                        *prev.char_spans,
                        CharSpan(sx0, sx1),
                        *nxt.char_spans,
                    )
                else:
                    merged_spans = ()
                out[-1] = OcrLine(merged_region, merged_text, float(merged_conf), merged_spans)
                continue
        out.append(nxt)
    return out


def split_spatial_panes(
    ordered_lines: Sequence[OcrLine],
    screen_w: int,
    screen_h: int,
    *,
    max_chars_per_pane: int = 2000,
) -> list[list[int]]:
    """Partition XY-cut ordered lines into independent spatial panes/chunks (each <= ~700 tokens).

    Keeps left/right split panes and the top OS menu bar independent so:
      1. Transformer inference stays in fast L=256..768 buckets (3-8ms), never hitting quadratic L=1536/2048.
      2. An unchanged app pane hits its exact pane cache in 0.00 ms when the OS menu bar clock/CPU%
         ticks or when an adjacent pane animates/types.
      3. A blinking cursor or live widget in one pane cannot shift token scores in another pane.
    """
    n = len(ordered_lines)
    if n == 0:
        return []

    menu_bar_y = max(32, min(40, int(screen_h * 0.03)))
    groups: list[list[int]] = [[0]]
    for i in range(1, n):
        prev = ordered_lines[i - 1].region
        cur = ordered_lines[i].region
        # Separate top OS menu bar (y <= menu_bar_y) from application content below it
        left_menu_bar = prev.bottom <= menu_bar_y and cur.y > menu_bar_y - 4
        # Jumping upwards by > 18% of screen height means XY-cut moved from bottom of left pane to top of right pane!
        jumped_up = (prev.y - cur.y) > max(120, int(screen_h * 0.18))
        cur_chars = sum(len(ordered_lines[j].text) + 1 for j in groups[-1])
        if (
            left_menu_bar
            or jumped_up
            or (cur_chars + len(ordered_lines[i].text) > max_chars_per_pane and len(groups[-1]) >= 4)
        ):
            groups.append([i])
        else:
            groups[-1].append(i)
    return groups


def order_lines(
    lines: Sequence[OcrLine],
    screen_w: int,
    screen_h: int,
    *,
    merge_words: bool = True,
) -> list[OcrLine]:
    """Return a new list of OcrLines in column-aware XY-cut reading order."""
    order = order_regions([ln.region for ln in lines], screen_w, screen_h)
    ordered = [lines[i] for i in order]
    return merge_same_row_lines(ordered) if merge_words else ordered
