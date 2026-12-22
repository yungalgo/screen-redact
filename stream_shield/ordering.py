"""Column-aware recursive XY-cut reading order, word joining, and O(N) spatial pane splitting."""

from __future__ import annotations

from collections.abc import Sequence

from .types import CharSpan, OcrLine, Region


def _find_widest_gap(intervals: list[tuple[int, int]], min_gap: int) -> float | None:
    if len(intervals) < 2:
        return None
    intervals.sort()
    cur_end = intervals[0][1]
    best_gap, best_mid = min_gap - 1, None
    for start, end in intervals[1:]:
        gap = start - cur_end
        if gap > best_gap:
            best_gap, best_mid = gap, (cur_end + start) * 0.5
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
    x_split = _find_widest_gap([(regions[i].x, regions[i].right) for i in indices], min_x_gap)
    y_split = _find_widest_gap([(regions[i].y, regions[i].bottom) for i in indices], min_y_gap)

    axis = "x" if (prefer_x and x_split is not None) else ("y" if y_split is not None else ("x" if x_split is not None else None))
    if axis == "x" and x_split is not None:
        left = [i for i in indices if regions[i].cx < x_split]
        right = [i for i in indices if regions[i].cx >= x_split]
        if left and right:
            return _xy_cut_indices(left, regions, min_x_gap=min_x_gap, min_y_gap=min_y_gap, prefer_x=False, depth=depth + 1) + _xy_cut_indices(right, regions, min_x_gap=min_x_gap, min_y_gap=min_y_gap, prefer_x=False, depth=depth + 1)
    if axis == "y" and y_split is not None:
        top = [i for i in indices if regions[i].cy < y_split]
        bot = [i for i in indices if regions[i].cy >= y_split]
        if top and bot:
            return _xy_cut_indices(top, regions, min_x_gap=min_x_gap, min_y_gap=min_y_gap, prefer_x=True, depth=depth + 1) + _xy_cut_indices(bot, regions, min_x_gap=min_x_gap, min_y_gap=min_y_gap, prefer_x=True, depth=depth + 1)

    median_h = sorted(regions[i].h for i in indices)[len(indices) // 2]
    row_tol = max(6, int(median_h * 0.6))
    rows: list[list[int]] = []
    row_sum: list[float] = []
    for idx in sorted(indices, key=lambda i: (regions[i].cy, regions[i].x)):
        cy = regions[idx].cy
        if rows and abs(cy - row_sum[-1] / len(rows[-1])) <= row_tol:
            rows[-1].append(idx)
            row_sum[-1] += cy
        else:
            rows.append([idx])
            row_sum.append(cy)
    out: list[int] = []
    for row in rows:
        row.sort(key=lambda i: regions[i].x)
        out.extend(row)
    return out


def order_regions(regions: Sequence[Region], screen_w: int, screen_h: int) -> list[int]:
    """Return an exact permutation placing regions in column-aware XY-cut reading order."""
    if len(regions) <= 1:
        return list(range(len(regions)))
    bar = max(36, int(screen_h * 0.04))
    top_y, bot_y = bar, screen_h - bar
    top_bar: list[int] = []
    body: list[int] = []
    bot_bar: list[int] = []
    for i, r in enumerate(regions):
        if r.bottom <= top_y:
            top_bar.append(i)
        elif r.y >= bot_y:
            bot_bar.append(i)
        else:
            body.append(i)
    top_bar.sort(key=lambda i: (regions[i].y, regions[i].x))
    bot_bar.sort(key=lambda i: (regions[i].y, regions[i].x))
    return (
        top_bar
        + _xy_cut_indices(
            body,
            regions,
            min_x_gap=max(48, int(screen_w * 0.035)),
            min_y_gap=max(36, int(screen_h * 0.045)),
            prefer_x=True,
        )
        + bot_bar
    )


def merge_same_row_lines(
    lines: Sequence[OcrLine],
    *,
    max_gap_ratio: float = 1.15,
    min_y_overlap: float = 0.55,
) -> list[OcrLine]:
    """Rejoin adjacent same-row word detections into logical lines preserving char_spans."""
    if len(lines) <= 1:
        return list(lines)
    out: list[OcrLine] = []
    for nxt in lines:
        if not nxt.text:
            continue
        if out:
            prev = out[-1]
            pr, nr = prev.region, nxt.region
            min_h, max_h = min(pr.h, nr.h), max(pr.h, nr.h)
            iy = min(pr.bottom, nr.bottom) - max(pr.y, nr.y)
            gap = nr.x - pr.right
            if (
                iy >= min_y_overlap * min_h
                and abs(pr.cy - nr.cy) <= 0.35 * max_h
                and -int(0.5 * max_h) <= gap <= int(max_gap_ratio * max_h)
                and nr.x >= pr.x
            ):
                n1, n2 = len(prev.text), len(nxt.text)
                if prev.char_spans and nxt.char_spans and len(prev.char_spans) == n1 and len(nxt.char_spans) == n2:
                    sx0 = min(pr.right, nr.x)
                    spans = (*prev.char_spans, CharSpan(sx0, max(sx0 + 1, nr.x)), *nxt.char_spans)
                else:
                    spans = ()
                out[-1] = OcrLine(
                    pr.include(nr),
                    f"{prev.text} {nxt.text}",
                    float((prev.confidence * n1 + nxt.confidence * n2) / max(1, n1 + n2)),
                    spans,
                )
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
    """O(N) partition of XY-cut ordered lines into independent spatial panes/chunks."""
    n = len(ordered_lines)
    if n == 0:
        return []
    menu_y = max(32, min(40, int(screen_h * 0.03)))
    jump_dy = max(120, int(screen_h * 0.18))
    groups: list[list[int]] = [[0]]
    cur_chars = len(ordered_lines[0].text) + 1
    for i in range(1, n):
        prev, cur = ordered_lines[i - 1].region, ordered_lines[i].region
        tlen = len(ordered_lines[i].text)
        if (
            (prev.bottom <= menu_y and cur.y > menu_y - 4)
            or (prev.y - cur.y) > jump_dy
            or (cur_chars + tlen > max_chars_per_pane and len(groups[-1]) >= 4)
        ):
            groups.append([i])
            cur_chars = tlen + 1
        else:
            groups[-1].append(i)
            cur_chars += tlen + 1
    return groups


def order_lines(
    lines: Sequence[OcrLine],
    screen_w: int,
    screen_h: int,
    *,
    merge_words: bool = True,
) -> list[OcrLine]:
    ordered = [lines[i] for i in order_regions([ln.region for ln in lines], screen_w, screen_h)]
    return merge_same_row_lines(ordered) if merge_words else ordered
