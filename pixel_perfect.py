"""RGB port of Composa Studio 17.45 PixelPerfect.Apply (f5aafe8f)."""

import math

import cv2
import numpy as np
from numba import njit


MAX_BACKGROUND_SHIFT = 96
DEFAULT_FEATHER = 5


def _register(source, edit):
    height, width = edit.shape[:2]
    if min(width, height) < 16:
        return None
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.022)
    targets, source_features = sift.detectAndCompute(cv2.cvtColor(source, cv2.COLOR_RGBA2GRAY), None)
    if len(targets) < 30:
        return None
    features, edit_features = sift.detectAndCompute(cv2.cvtColor(edit, cv2.COLOR_RGBA2GRAY), None)
    if len(features) < 30:
        return None

    train, dest, check, expected = [], [], [], []
    for pair in cv2.BFMatcher(cv2.NORM_L2).knnMatch(edit_features, source_features, k=2):
        if len(pair) != 2 or pair[0].distance >= 0.76 * pair[1].distance:
            continue
        point = features[pair[0].queryIdx].pt
        match = targets[pair[0].trainIdx].pt
        if (int(point[0] / 48) + int(point[1] / 48)) % 2 == 0:
            train.append(point)
            dest.append(match)
        else:
            check.append(point)
            expected.append(match)
    if len(train) + len(check) < 26 or min(len(train), len(check)) < 10:
        return None

    train = np.asarray(train, dtype=np.float32)
    dest = np.asarray(dest, dtype=np.float32)
    check = np.asarray(check, dtype=np.float32).reshape(-1, 1, 2)
    expected = np.asarray(expected, dtype=np.float32).reshape(-1, 1, 2)
    affine, _ = cv2.estimateAffinePartial2D(train, dest, ransacReprojThreshold=2)
    perspective, _ = cv2.findHomography(train, dest, cv2.RANSAC, 2.5)
    corners = np.asarray([(0, 0), (width, 0), (0, height), (width, height)], dtype=np.float32)[None]
    similarity = np.vstack((affine, [0, 0, 1])) if affine is not None else None
    best = np.median(np.linalg.norm(check - expected, axis=2))
    chosen = None
    for matrix in (similarity, perspective):
        if matrix is None or not np.isfinite(matrix).all():
            continue
        warped_corners = cv2.perspectiveTransform(corners, matrix)
        if np.any(np.linalg.norm(warped_corners - corners, axis=2) > 0.045 * min(width, height)):
            continue
        projected = cv2.perspectiveTransform(check, matrix)
        error = np.median(np.linalg.norm(projected - expected, axis=2))
        if error < float(best) * 0.84 and best - error > 0.16 and error < 1.8:
            chosen, best = matrix, error
    return chosen


def _tone_curve(source, edit):
    """Fit a separate redraw curve to each RGB channel."""
    curves = []
    minimum = max(1, source.shape[0] * source.shape[1] // 200)
    values = np.clip((np.arange(256, dtype=np.float32) - 7.5) / 16, 0, 15)
    left = values.astype(np.intp)
    right = np.minimum(left + 1, 15)
    fraction = (values - left).astype(np.float32)
    for channel in range(3):
        original = source[:, :, channel].astype(np.int32)
        delta = edit[:, :, channel] - original
        index = original // 16 * 511 + delta + 255
        counts = np.bincount(index.ravel(), minlength=16 * 511).reshape(16, 511)
        totals = counts.sum(axis=1)
        supported = totals >= minimum
        shifts = (np.argmax(counts.cumsum(axis=1) * 2 >= totals[:, None], axis=1) - 255).astype(np.float32)
        shifts[~supported] = 0
        curve = shifts[left] * (1 - fraction) + shifts[right] * fraction
        curve = np.where(supported[right], curve, shifts[left])
        curves.append(np.where(supported[left], curve, shifts[right]))
    return np.stack(curves, axis=1)


def _change_scores(source, edit):
    smooth_source = cv2.GaussianBlur(source, (0, 0), 1.5)
    smooth_edit = cv2.GaussianBlur(edit, (0, 0), 1.5)
    curve = _tone_curve(smooth_source, smooth_edit)
    source_rgb = smooth_source[:, :, :3]
    delta = smooth_edit[:, :, :3].astype(np.float32) - source_rgb
    score = np.max(np.abs(delta), axis=2)
    drift = np.median(score)
    bound = min(MAX_BACKGROUND_SHIFT, 2 * drift + 6)
    np.clip(curve, -bound, bound, out=curve)
    delta -= curve[source_rgb, np.arange(3)]
    high = delta.max(axis=2)
    low = delta.min(axis=2)
    contrast = np.maximum(np.maximum(high, -low), high - low)
    detail = cv2.min(cv2.absdiff(source, smooth_source), cv2.absdiff(edit, smooth_edit))
    noise = np.max(cv2.blur(detail, (9, 9))[:, :, :3], axis=2).astype(np.float32)
    return np.minimum(score * 1.25, contrast) / (1 + noise / 18), drift


def _extend_removals(source, edit, region, kernel):
    before = cv2.morphologyEx(source, cv2.MORPH_GRADIENT, kernel)[:, :, :3].max(axis=2)
    after = cv2.morphologyEx(edit, cv2.MORPH_GRADIENT, kernel)[:, :, :3].max(axis=2)
    flat = (after <= 12).astype(np.uint8)
    seeds = ((region != 0) & (before > after.astype(np.int16) + 7)).astype(np.uint8) & flat
    if cv2.countNonZero(seeds):
        for _ in range(8):
            seeds = cv2.dilate(seeds, kernel) & flat
        region |= seeds


def _change_distance(source, edit):
    score, drift = _change_scores(source, edit)
    median = np.median(score)
    high = max(16, median * 3 + 6)
    low = max(4, median * np.float32(1.7) + 2)
    strong = score > high
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    significant = strong & (labels != 0)
    ids = labels[significant]
    scores = score[significant]
    peaks = np.zeros(count, dtype=np.float32)
    np.maximum.at(peaks, ids, scores)
    energy = np.bincount(ids, weights=(scores - high).astype(np.float64) ** 1.5, minlength=count)
    minimum_peak = max(high + min(np.float32(1.4) * drift, 5 * median), peaks.max() * np.float32(0.35))
    limit = max(200, energy.max() * 0.002)
    keep = (peaks >= minimum_peak) & (energy > limit) & (stats[:, cv2.CC_STAT_AREA] >= 16)
    if not keep.any():
        return None, drift > MAX_BACKGROUND_SHIFT
    region = keep[labels].astype(np.uint8)
    allowed = cv2.morphologyEx(((score > low) | (region != 0)).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    steps = int(np.clip(36 - 3 * median - np.float32(1.5) * drift, 2, 24))
    for _ in range(steps):
        region = cv2.dilate(region, kernel) & allowed
    _extend_removals(source, edit, region, kernel)
    return cv2.distanceTransform(1 - region, cv2.DIST_L2, cv2.DIST_MASK_5), False


@njit(inline="always")
def _smooth_weight(value):
    t = min(max(value, np.float32(0)), np.float32(1))
    return t * t * (np.float32(3) - np.float32(2) * t)


@njit(inline="always")
def _max_rgb(r, g, b):
    return max(abs(r), abs(g), abs(b))


@njit(inline="always")
def _affinity(first, second):
    delta = _max_rgb(first[0] - second[0], first[1] - second[1], first[2] - second[2])
    return _smooth_weight(np.float32(1) - delta / np.float32(28))


@njit
def _diffuse_offsets(field, colors, stable):
    """Successive over-relaxation, in the same row-major order as Composa."""
    height, width = stable.shape
    flat_colors = colors.reshape(-1, 3)
    flat_field = field.reshape(-1, 3)
    connections = np.empty((height * width, 4), dtype=np.float32)
    neighbors = np.empty((height * width, 4), dtype=np.int32)
    active = np.empty(height * width, dtype=np.int32)
    count = 0
    for y in range(height):
        for x in range(width):
            if stable[y, x] >= np.float32(0.999):
                continue
            i = y * width + x
            neighbors[i, 0] = i - 1 if x else i
            neighbors[i, 1] = i + 1 if x + 1 < width else i
            neighbors[i, 2] = i - width if y else i
            neighbors[i, 3] = i + width if y + 1 < height else i
            for j in range(4):
                neighbor = neighbors[i, j]
                connections[i, j] = _affinity(flat_colors[i], flat_colors[neighbor]) if neighbor != i else 0
            total = connections[i, 0] + connections[i, 1] + connections[i, 2] + connections[i, 3]
            if total > 0:
                connections[i] /= total
                active[count] = i
                count += 1

    for _ in range(240):
        largest = np.float32(0)
        for i in active[:count]:
            squared = np.float32(0)
            for channel in range(3):
                mean = np.float32(0)
                for j in range(4):
                    mean += connections[i, j] * flat_field[neighbors[i, j], channel]
                step = (mean - flat_field[i, channel]) * np.float32(1.85)
                flat_field[i, channel] += step
                squared += step * step
            largest = max(largest, squared)
        if largest < np.float32(0.0001):
            break


@njit
def _upsample_offset(colors, field, edit, distance, feather_px):
    height, width = distance.shape
    grid_h, grid_w = colors.shape[:2]
    result = np.zeros((height, width, 3), dtype=np.float32)
    for y in range(height):
        v = max(np.float32(0), (np.float32(y) + np.float32(0.5)) * np.float32(grid_h)
                / np.float32(height) - np.float32(0.5))
        for x in range(width):
            if distance[y, x] >= feather_px:
                continue
            u = max(np.float32(0), (np.float32(x) + np.float32(0.5)) * np.float32(grid_w)
                    / np.float32(width) - np.float32(0.5))
            r, g, b = np.float32(edit[y, x, 0]), np.float32(edit[y, x, 1]), np.float32(edit[y, x, 2])
            weight = np.float32(0)
            for j in range(max(0, int(v) - 2), min(int(v) + 4, grid_h)):
                for i in range(max(0, int(u) - 2), min(int(u) + 4, grid_w)):
                    color = colors[j, i]
                    delta = _max_rgb(r - color[0], g - color[1], b - color[2])
                    affinity = _smooth_weight(np.float32(1) - delta / np.float32(28))
                    if affinity <= 0:
                        continue
                    du, dv = np.float32(i) - u, np.float32(j) - v
                    squared = np.float32(1) + du * du + dv * dv
                    gain = affinity / (squared * squared)
                    for c in range(3):
                        result[y, x, c] += gain * field[j, i, c]
                    weight += gain
            result[y, x] /= max(np.float32(0.02), weight)
    return result


def _background_correction(source, edit, distance, feather_px):
    height, width = distance.shape
    scale = min(0.25, 384.0 / max(width, height))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    original = cv2.resize(source, size, interpolation=cv2.INTER_AREA)[:, :, :3].astype(np.float32)
    colors = cv2.resize(edit, size, interpolation=cv2.INTER_AREA)[:, :, :3].astype(np.float32)
    stable = cv2.resize((distance > feather_px).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    offsets = original - colors
    known = (stable >= 0.999) & (np.max(np.abs(offsets), axis=2) <= MAX_BACKGROUND_SHIFT)
    offsets[~known] = 0
    _diffuse_offsets(offsets, colors, stable)
    return _upsample_offset(colors, offsets, edit, distance, feather_px)


@njit
def _composite(source, edit, distance, correction, feather_px):
    height, width = source.shape[:2]
    analysis_h, analysis_w = distance.shape
    result = np.empty((height, width, 3), dtype=np.uint8)
    restored = np.zeros((height, width), dtype=np.bool_)
    for y in range(height):
        row = y * analysis_h // height
        for x in range(width):
            col = x * analysis_w // width
            d = distance[row, col]
            if d >= feather_px:
                result[y, x] = source[y, x, :3]
                restored[y, x] = True
                continue
            a, b = source[y, x], edit[y, x]
            r = np.float32(b[0]) - np.float32(a[0])
            g = np.float32(b[1]) - np.float32(a[1])
            blue = np.float32(b[2]) - np.float32(a[2])
            difference = _max_rgb(r, g, blue)
            if difference == 0:
                result[y, x] = a[:3]
                restored[y, x] = True
                continue
            field = correction[row, col]
            residual = _max_rgb(r + field[0], g + field[1], blue + field[2])
            gain = _smooth_weight(difference / np.float32(14)) if residual > difference else np.float32(1)
            mix = _smooth_weight(np.float32(1) - d / np.float32(feather_px))
            edge = _smooth_weight(d / np.float32(3))
            mix *= np.float32(1) - edge * (np.float32(1) - _smooth_weight(
                (min(difference, residual) - np.float32(5)) / np.float32(15)))
            for c in range(3):
                value = np.float32(a[c]) + mix * (np.float32(b[c]) - np.float32(a[c]) + gain * field[c])
                result[y, x, c] = min(max(np.rint(value), 0), 255)
    return result, restored


def restore_rgb8(source_rgb, edit_rgb, feather_px=DEFAULT_FEATHER):
    """Return composited RGB8 and pixels to copy from the reference float tensor."""
    height, width = source_rgb.shape[:2]
    if np.array_equal(source_rgb, edit_rgb):
        return source_rgb, np.ones((height, width), dtype=bool)

    # Opaque RGBA matches the channel layout used by Composa's OpenCV passes.
    source = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2RGBA)
    edit = cv2.cvtColor(edit_rgb, cv2.COLOR_RGB2RGBA)
    scale = min(1, math.sqrt(2_000_000 / (width * height)))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    small_source = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
    small_edit = cv2.resize(edit, size, interpolation=cv2.INTER_AREA)
    transform = _register(small_source, small_edit)
    if transform is not None:
        factors = np.diag((size[0] / width, size[1] / height, 1))
        mapping = np.linalg.inv(factors) @ transform @ factors
        edit = cv2.warpPerspective(edit, mapping, (width, height), flags=cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_REFLECT_101)
        small_edit = cv2.resize(edit, size, interpolation=cv2.INTER_AREA)

    distance, global_edit = _change_distance(small_source, small_edit)
    if global_edit:
        return edit[:, :, :3], np.zeros((height, width), dtype=bool)
    if distance is None:
        return source_rgb, np.ones((height, width), dtype=bool)
    if feather_px == 0:
        unchanged = cv2.resize(distance, (width, height), interpolation=cv2.INTER_NEAREST) > 0
        unchanged |= np.all(source_rgb == edit[:, :, :3], axis=2)
        return np.where(unchanged[..., None], source_rgb, edit[:, :, :3]), unchanged
    correction = _background_correction(small_source, small_edit, distance, feather_px)
    return _composite(source, edit, distance, correction, feather_px)
