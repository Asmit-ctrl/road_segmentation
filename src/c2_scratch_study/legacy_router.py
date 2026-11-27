"""Bounded, prediction-only road connection proposal, learning, and verification.

Ground truth is accepted only by ``label_candidates`` and ``fit_linker``.  Every
function in the deployment path operates on model probabilities and geometry.
Distances are pixels at the configured inference resolution, not metres.
"""
from pathlib import Path
import json
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import route_through_array
from skimage.morphology import skeletonize


FEATURE_NAMES = [
    "gap_mean_probability", "gap_min_probability", "gap_low_evidence_fraction",
    "endpoint_distance", "start_alignment", "end_alignment", "mean_route_cost",
    "tortuosity", "start_width", "end_width", "gap_fraction",
    "route_mean_probability", "end_is_endpoint",
]
_OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def _cfg(cfg, key, default):
    aliases = {"base_threshold": "pixel_threshold", "route_padding": "route_margin",
               "max_route_tortuosity": "max_tortuosity", "scribble_radius": "prompt_radius",
               "verification_radius": "edit_radius"}
    return getattr(cfg, key, getattr(cfg, aliases.get(key, key), default))


def _probability(prob):
    prob = np.asarray(prob, dtype=np.float32).squeeze()
    if prob.ndim != 2 or min(prob.shape) < 2:
        raise ValueError("Expected a 2D probability map with both dimensions >= 2")
    if not np.isfinite(prob).all():
        raise ValueError("Probability map contains NaN or infinity")
    return np.clip(prob, 0.0, 1.0)


def _neighbours(skel, point):
    y, x = map(int, point)
    h, w = skel.shape
    return [(y + dy, x + dx) for dy, dx in _OFFSETS
            if 0 <= y + dy < h and 0 <= x + dx < w and skel[y + dy, x + dx]]


def _outward_tangent(skel, endpoint, steps=7):
    start = tuple(map(int, endpoint))
    current, previous = start, None
    for _ in range(steps):
        options = [n for n in _neighbours(skel, current) if n != previous]
        if len(options) != 1:
            break
        previous, current = current, options[0]
    vec = np.asarray(start, np.float64) - np.asarray(current, np.float64)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else np.zeros(2, np.float64)


def _path_length(path):
    return float(np.linalg.norm(np.diff(path.astype(float), axis=0), axis=1).sum())


def propose_candidates(prob, cfg, seed_mask=None):
    """Find endpoint pairs and endpoint-to-road T-junction proposals, without GT.

    Evidence-weighted routes are calculated in bounded ROIs. Candidate count,
    endpoints, neighbours, gap length, and ROI area all have hard upper bounds.
    Existing components are not joined unless their image evidence later passes
    the trained classifier and deterministic verification gates.
    """
    prob = _probability(prob)
    threshold = float(_cfg(cfg, "base_threshold", 0.5))
    base = prob >= threshold if seed_mask is None else np.asarray(seed_mask, bool)
    skel = skeletonize(base)
    if not skel.any():
        return []
    neighbours = ndi.convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - skel
    endpoints = np.argwhere(skel & (neighbours == 1))
    max_endpoints = max(0, int(_cfg(cfg, "max_endpoints", 64)))
    if not len(endpoints) or max_endpoints == 0:
        return []
    # Stable spread across the image when pathological masks contain many ends.
    if len(endpoints) > max_endpoints:
        endpoints = endpoints[np.linspace(0, len(endpoints) - 1, max_endpoints).astype(int)]
    labels, _ = ndi.label(base, structure=np.ones((3, 3), np.uint8))
    width = 2 * ndi.distance_transform_edt(base)
    max_gap = float(_cfg(cfg, "max_gap", 64.0))
    min_gap = float(_cfg(cfg, "min_gap", 3.0))
    nearest_limit = max(1, int(_cfg(cfg, "candidate_neighbours", 4)))
    max_candidates = max(0, int(_cfg(cfg, "max_candidates", 96)))
    allow_same = bool(_cfg(cfg, "allow_same_component", False))
    tree = cKDTree(endpoints)
    proposals = []
    seen = set()
    for i, start in enumerate(endpoints):
        distances, indices = tree.query(start, k=min(len(endpoints), nearest_limit + 1), distance_upper_bound=max_gap)
        for distance, j in zip(np.atleast_1d(distances), np.atleast_1d(indices)):
            if not np.isfinite(distance) or j >= len(endpoints) or int(j) == i or distance < min_gap:
                continue
            end = endpoints[int(j)]
            if not allow_same and labels[tuple(start)] == labels[tuple(end)]:
                continue
            pair = tuple(sorted((tuple(start), tuple(end))))
            if pair not in seen:
                seen.add(pair)
                proposals.append((float(distance), tuple(start), tuple(end), True))
        # Missing branches often terminate beside a continuous road, not another
        # endpoint. Sample the nearest anchor on each of a bounded number of
        # other connected components; these are explicitly tagged as T-junctions.
        if _cfg(cfg, "include_junction_candidates", True):
            y, x = map(int, start)
            radius = int(math.ceil(max_gap))
            y0, y1 = max(0, y - radius), min(prob.shape[0], y + radius + 1)
            x0, x1 = max(0, x - radius), min(prob.shape[1], x + radius + 1)
            local = np.argwhere(skel[y0:y1, x0:x1]) + (y0, x0)
            if len(local):
                distances = np.linalg.norm(local - start, axis=1)
                order = np.argsort(distances, kind="stable")
                components_seen = set()
                for index in order:
                    end = local[index]
                    component = int(labels[tuple(end)])
                    distance = float(distances[index])
                    if distance > max_gap:
                        break
                    if component == labels[tuple(start)] or component in components_seen or distance < min_gap:
                        continue
                    components_seen.add(component)
                    pair = tuple(sorted((tuple(start), tuple(end))))
                    if pair not in seen:
                        seen.add(pair)
                        proposals.append((distance, tuple(start), tuple(end), bool(neighbours[tuple(end)] == 1)))
                    if len(components_seen) >= int(_cfg(cfg, "junction_neighbours", 2)):
                        break
    proposals.sort(key=lambda p: (p[0], p[1], p[2]))
    # Reserve proposal capacity for longer candidate links as well as short ones.
    short=[p for p in proposals if p[0] < 48]
    long=[p for p in proposals if p[0] >= 48]
    from itertools import zip_longest
    proposals=[p for pair in zip_longest(short,long) for p in pair if p is not None]
    candidates = []
    pad = max(2, int(_cfg(cfg, "route_padding", 12)))
    low_evidence = float(_cfg(cfg, "low_evidence_probability", 0.15))
    max_roi_pixels = int(_cfg(cfg, "max_route_roi_pixels", 40000))
    for distance, start, end, end_is_endpoint in proposals:
        if len(candidates) >= max_candidates:
            break
        y0 = max(0, min(start[0], end[0]) - pad)
        y1 = min(prob.shape[0], max(start[0], end[0]) + pad + 1)
        x0 = max(0, min(start[1], end[1]) - pad)
        x1 = min(prob.shape[1], max(start[1], end[1]) + pad + 1)
        if (y1 - y0) * (x1 - x0) > max_roi_pixels:
            continue
        local = prob[y0:y1, x0:x1]
        cost = 0.05 + (1 - local) ** 2 + 2 * (local < low_evidence)
        route, total_cost = route_through_array(cost, (start[0] - y0, start[1] - x0),
                                              (end[0] - y0, end[1] - x0),
                                              fully_connected=True, geometric=True)
        path = np.asarray(route, np.int32) + (y0, x0)
        values = prob[path[:, 0], path[:, 1]]
        gap = ~base[path[:, 0], path[:, 1]]
        if not gap.any():
            continue
        gap_values = values[gap]
        length = max(_path_length(path), 1e-6)
        direction = (np.asarray(end, float) - np.asarray(start, float)) / max(distance, 1e-6)
        alignment_start = float(np.dot(_outward_tangent(skel, start), direction))
        alignment_end = float(np.dot(_outward_tangent(skel, end), -direction)) if end_is_endpoint else 1.0
        features = np.asarray([
            gap_values.mean(), gap_values.min(), (gap_values < low_evidence).mean(),
            distance, alignment_start, alignment_end, total_cost / length,
            length / max(distance, 1e-6), width[start], width[end], gap.mean(),
            values.mean(), float(end_is_endpoint),
        ], dtype=np.float32)
        if not np.isfinite(features).all():
            continue
        candidates.append({"path": path, "features": features, "start": list(map(int, start)),
                           "end": list(map(int, end)), "end_is_endpoint": end_is_endpoint})
    return candidates


def label_candidates(candidates, gt, tolerance=2.0, positive_fraction=0.90):
    """Training-only labels: same GT component and route within a road tube.

    All remaining candidates are negative, including plausible-looking false
    shortcuts. Real prediction candidates provide hard negatives automatically.
    """
    gt = np.asarray(gt, bool).squeeze()
    if gt.ndim != 2:
        raise ValueError("GT must be a 2D binary mask")
    distance = ndi.distance_transform_edt(~gt)
    components, _ = ndi.label(gt, structure=np.ones((3, 3), np.uint8))
    # Assign endpoints to their nearest GT component within tolerance.
    if gt.any():
        _, nearest = ndi.distance_transform_edt(~gt, return_indices=True)
    result = []
    for candidate in candidates:
        path = np.asarray(candidate["path"], int)
        inside = distance[path[:, 0], path[:, 1]] <= tolerance
        same_component = False
        if gt.any() and inside[0] and inside[-1]:
            a = components[tuple(nearest[:, path[0, 0], path[0, 1]])]
            b = components[tuple(nearest[:, path[-1, 0], path[-1, 1]])]
            same_component = a > 0 and a == b
        result.append(float(same_component and inside.mean() >= positive_fraction))
    return np.asarray(result, np.float32)


def training_only_synthetic_examples(gt, cfg, seed=42):
    """Supplement link-training data with artificial gaps and false road stubs.

    CALL ONLY WITH LINK-TRAIN GROUND TRUTH. Never call on validation/test labels.
    Candidate extraction and feature calculation still use only the corrupted
    probability image. These probabilities are constructed from GT, hence have
    a domain gap relative to real model predictions. They supplement real
    prediction candidates; they are neither benchmark results nor calibration
    examples. The caller must report their count separately.
    """
    gt = np.asarray(gt, bool).squeeze()
    if gt.ndim != 2:
        raise ValueError("GT must be a binary 2D mask")
    dimension = len(FEATURE_NAMES)
    if not gt.any():
        return np.empty((0, dimension), np.float32), np.empty(0, np.float32)
    rng = np.random.default_rng(seed)
    skel = skeletonize(gt)
    count = ndi.convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - skel
    centres = np.argwhere(skel & (count == 2))
    rng.shuffle(centres)
    distance_inside = ndi.distance_transform_edt(gt)
    tolerance = float(_cfg(cfg, "gt_tolerance", 2.0))
    positive_fraction = float(_cfg(cfg, "link_label_coverage", 0.90))
    samples = max(0, int(_cfg(cfg, "synthetic_examples_per_image", 2)))
    limit = max(0, int(_cfg(cfg, "max_synthetic_candidates_per_image", 16)))
    features, labels = [], []
    yy, xx = np.ogrid[:gt.shape[0], :gt.shape[1]]
    base = np.where(gt, 0.93, 0.015).astype(np.float32)

    def collect(probability):
        candidates = propose_candidates(probability, cfg)
        values = label_candidates(candidates, gt, tolerance, positive_fraction)
        for candidate, value in zip(candidates, values):
            if len(features) >= limit:
                break
            features.append(candidate["features"])
            labels.append(value)

    made = 0
    for cy, cx in centres:
        if made >= samples or len(features) >= limit:
            break
        # A disk larger than the local half-width breaks the whole road, rather
        # than punching a hole that leaves the component connected around it.
        radius = max(3, int(math.ceil(distance_inside[cy, cx])) + 2)
        radius = min(radius, max(3, int(_cfg(cfg, "max_gap", 64)) // 3))
        if min(cy, cx, gt.shape[0] - cy - 1, gt.shape[1] - cx - 1) < radius + 4:
            continue
        gap = ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius ** 2
        probability = base.copy()
        probability[gap & gt] = rng.uniform(0.25, 0.45)
        before = len(features)
        collect(probability)
        if len(features) > before:
            made += 1

    # Hard negative supplement: false predicted road fragments within an
    # entirely unlabelled background corridor. High gap probability makes
    # geometric/evidence filtering alone insufficient; the learner sees false
    # links too. Real model false positives remain the primary negative source.
    distance_outside = ndi.distance_transform_edt(~gt)
    half_length = min(22, max(8, (min(gt.shape) - 6) // 3))
    gap_half = max(2, int(_cfg(cfg, "min_gap", 3)) // 2 + 1)
    locations = np.argwhere(distance_outside > tolerance + 2)
    rng.shuffle(locations)
    for cy, cx in locations[:200]:
        if len(features) >= limit:
            break
        vertical = bool(rng.integers(0, 2))
        offsets = np.arange(-half_length, half_length + 1)
        ys = cy + offsets if vertical else np.full(len(offsets), cy)
        xs = np.full(len(offsets), cx) if vertical else cx + offsets
        if ys.min() < 1 or xs.min() < 1 or ys.max() >= gt.shape[0] - 1 or xs.max() >= gt.shape[1] - 1:
            continue
        if (distance_outside[ys, xs] <= tolerance + 2).any():
            continue
        probability = base.copy()
        probability[ys, xs] = np.where(np.abs(offsets) <= gap_half, 0.35, 0.90)
        collect(probability)
        break
    if not features:
        return np.empty((0, dimension), np.float32), np.empty(0, np.float32)
    return np.stack(features).astype(np.float32), np.asarray(labels, np.float32)


def fit_linker(train_features, train_labels, cal_features, cal_labels, outdir, cfg=None):
    """Fit a small supervised logistic edge scorer, calibrate only on validation.

    A constant reject policy is used if either fitting or calibration lacks
    both classes. This failure is saved explicitly; no invented links are made.
    """
    import torch
    import torch.nn.functional as F

    dimension = len(FEATURE_NAMES)
    train_features = np.asarray(train_features, np.float32).reshape(-1, dimension)
    train_labels = np.asarray(train_labels, np.float32).reshape(-1)
    cal_features = np.asarray(cal_features, np.float32).reshape(-1, dimension)
    cal_labels = np.asarray(cal_labels, np.float32).reshape(-1)
    if len(train_features) != len(train_labels) or len(cal_features) != len(cal_labels):
        raise ValueError("Features and labels must have equal lengths")
    if not all(np.isfinite(x).all() for x in (train_features, train_labels, cal_features, cal_labels)):
        raise ValueError("Linker data contains nonfinite values")
    if not all(np.isin(y, [0, 1]).all() for y in (train_labels, cal_labels)):
        raise ValueError("Link labels must be binary")
    diagnostics = {"train_candidates": len(train_labels), "train_positive": int(train_labels.sum()),
                   "calibration_candidates": len(cal_labels), "calibration_positive": int(cal_labels.sum()),
                   "calibration_source": "validation_only", "status": "constant_reject"}
    bundle = {"feature_names": FEATURE_NAMES, "mean": np.zeros(dimension).tolist(),
              "std": np.ones(dimension).tolist(), "weight": np.zeros(dimension).tolist(),
              "bias": -20.0, "threshold": 1.01, "diagnostics": diagnostics}
    if len(train_labels) < int(_cfg(cfg, "linker_min_samples", 4)) or len(np.unique(train_labels)) != 2:
        diagnostics["reason"] = "Insufficient training candidates or training lacks both classes"
    else:
        mean, std = train_features.mean(0), train_features.std(0).clip(1e-4)
        inputs = torch.from_numpy((train_features - mean) / std)
        targets = torch.from_numpy(train_labels).view(-1, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = torch.nn.Linear(dimension, 1)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.025, weight_decay=1e-3)
            pos_weight = torch.tensor([(len(train_labels) - train_labels.sum()) / max(float(train_labels.sum()), 1)])
            for _ in range(int(_cfg(cfg, "linker_epochs", 160))):
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(inputs), targets, pos_weight=pos_weight)
                loss.backward()
                optimizer.step()
            bundle.update(mean=mean.tolist(), std=std.tolist(),
                          weight=model.weight.detach().numpy().reshape(-1).tolist(),
                          bias=float(model.bias.detach().item()))
        if len(cal_labels) < 2 or len(np.unique(cal_labels)) != 2:
            diagnostics["reason"] = "Validation calibration lacks both classes; reject all links"
        else:
            logits = ((cal_features - mean) / std) @ np.asarray(bundle["weight"]) + bundle["bias"]
            scores = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
            choices = []
            for threshold in np.unique(np.r_[np.linspace(0.50, 0.95, 10), scores]):
                selected = scores >= threshold
                tp = int((selected & (cal_labels == 1)).sum())
                fp = int((selected & (cal_labels == 0)).sum())
                fn = int((~selected & (cal_labels == 1)).sum())
                precision = tp / max(tp + fp, 1)
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if precision >= 0.80 and tp:
                    choices.append((f1, precision, float(threshold)))
            if choices:
                f1, precision, threshold = max(choices)
                bundle["threshold"] = threshold
                diagnostics.update(status="trained_and_calibrated", calibration_f1=f1,
                                   calibration_precision=precision)
            else:
                diagnostics["reason"] = "No validation threshold meets 80% precision; reject all links"
    output = Path(outdir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "linker.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def score_candidates(bundle, candidates):
    if not candidates:
        return np.empty(0, np.float32)
    if bundle["diagnostics"].get("status") == "constant_reject":
        return np.zeros(len(candidates), np.float32)
    features = np.stack([c["features"] for c in candidates])
    logits = ((features - np.asarray(bundle["mean"])) / np.asarray(bundle["std"])) @ np.asarray(bundle["weight"]) + bundle["bias"]
    return (1 / (1 + np.exp(-np.clip(logits, -40, 40)))).astype(np.float32)


def _plausible(candidate, cfg):
    f = candidate["features"]
    return bool(f[0] >= _cfg(cfg, "min_route_evidence", 0.20)
                and f[2] <= _cfg(cfg, "max_low_evidence_fraction", 0.65)
                and f[4] >= _cfg(cfg, "min_tangent_alignment", 0.0)
                and f[5] >= _cfg(cfg, "min_tangent_alignment", 0.0)
                and f[7] <= _cfg(cfg, "max_route_tortuosity", 1.8))


def make_prompts(prob, candidates, scores, threshold, cfg):
    """Return (positive scribble, negative scribble, accepted candidates).

    Negative prompts require strong background evidence. A rejected candidate is
    not itself a negative prompt, because rejection does not establish non-road.
    """
    prob = _probability(prob)
    scores = np.asarray(scores, float)
    if len(scores) != len(candidates):
        raise ValueError("Expected one score per candidate")
    positive = np.zeros(prob.shape, np.float32)
    accepted = []
    occupied = np.zeros(prob.shape, bool)
    for index in np.argsort(-scores, kind="stable"):
        candidate = candidates[int(index)]
        if scores[index] < threshold or not _plausible(candidate, cfg):
            continue
        path = candidate["path"]
        # Multiple candidates may share an endpoint, but avoid retracing a
        # previously added gap and drawing redundant conflicting scribbles.
        gap = prob[path[:, 0], path[:, 1]] < _cfg(cfg, "base_threshold", 0.5)
        if gap.any() and occupied[path[gap, 0], path[gap, 1]].mean() > 0.50:
            continue
        positive[path[:, 0], path[:, 1]] = 1
        occupied[path[:, 0], path[:, 1]] = True
        accepted.append(dict(candidate, score=float(scores[index])))
        if len(accepted) >= int(_cfg(cfg, "max_accepted_links", 16)):
            break
    radius = max(0, int(_cfg(cfg, "scribble_radius", 1)))
    if radius:
        positive = ndi.binary_dilation(positive > 0, iterations=radius).astype(np.float32)
    negative = ((prob < float(_cfg(cfg, "negative_prompt_threshold", 0.03))) &
                ~ndi.binary_dilation(positive > 0, iterations=3)).astype(np.float32)
    return positive, negative, accepted


def verify_refinement(base_prob, refined_prob, accepted, cfg):
    """Conservative local additions, gated by image evidence and route connectivity.

    The original predicted foreground is retained. Refinement is allowed only
    near accepted routes and only when it actually connects the proposed ends.
    There is no GT argument and no oracle acceptance decision.
    """
    base_prob, refined_prob = _probability(base_prob), _probability(refined_prob)
    if base_prob.shape != refined_prob.shape:
        raise ValueError("Base and refined probability shapes differ")
    threshold = float(_cfg(cfg, "base_threshold", 0.5))
    base = base_prob >= threshold
    corrected = base.copy()
    diagnostics = {"proposed_links": len(accepted), "verified_links": 0,
                   "rejected_geometry": 0, "rejected_disconnected": 0,
                   "added_pixels": 0, "removed_pixels": 0}
    radius = max(1, int(_cfg(cfg, "verification_radius", 4)))
    for candidate in accepted:
        if not _plausible(candidate, cfg):
            diagnostics["rejected_geometry"] += 1
            continue
        path = np.asarray(candidate["path"], int)
        region = np.zeros(base.shape, bool)
        region[path[:, 0], path[:, 1]] = True
        region = ndi.binary_dilation(region, iterations=radius)
        additions = region & (refined_prob >= float(_cfg(cfg, "refine_threshold", 0.5)))
        additions &= base_prob >= float(_cfg(cfg, "verification_min_base_probability", 0.10))
        tentative = corrected | additions
        components, _ = ndi.label(tentative, structure=np.ones((3, 3), np.uint8))
        start, end = tuple(candidate["start"]), tuple(candidate["end"])
        if components[start] == 0 or components[start] != components[end]:
            diagnostics["rejected_disconnected"] += 1
            continue
        # Accept only additions connected to the proposed endpoints, not
        # isolated false blobs within the permitted corridor.
        additions &= components == components[start]
        corrected |= additions
        diagnostics["verified_links"] += 1
    diagnostics["added_pixels"] = int((corrected & ~base).sum())
    return corrected, diagnostics


def skeleton_graph(mask):
    """JSON-serializable 8-neighbour pixel graph, with diagonal corner pruning.

    Node coordinates use image (x, y), not georeferenced coordinates. Pixel nodes
    are retained deliberately so loops and junctions survive without lossy
    heuristic chain compression. Diagonal edges are omitted when an orthogonal
    two-step route exists, avoiding triangles at right-angle/T junctions.
    """
    mask = np.asarray(mask, bool).squeeze()
    if mask.ndim != 2:
        raise ValueError("Mask must be 2D")
    skel = skeletonize(mask)
    coords = np.argwhere(skel)
    mapping = {tuple(map(int, coordinate)): i for i, coordinate in enumerate(coords)}
    edges = []
    degrees = np.zeros(len(coords), int)
    for i, (y, x) in enumerate(coords):
        y, x = int(y), int(x)
        for yy, xx in _neighbours(skel, (y, x)):
            j = mapping[(yy, xx)]
            if j <= i:
                continue
            if yy != y and xx != x and (skel[y, xx] or skel[yy, x]):
                continue
            edges.append({"source": i, "target": j, "length_pixels": float(math.hypot(yy - y, xx - x))})
            degrees[i] += 1
            degrees[j] += 1
    nodes = [{"id": i, "x": int(x), "y": int(y), "degree": int(degrees[i])}
             for i, (y, x) in enumerate(coords)]
    return {"coordinate_system": "image_pixels_xy", "shape": list(mask.shape),
            "nodes": nodes, "edges": edges,
            "endpoints": [n["id"] for n in nodes if n["degree"] == 1],
            "junctions": [n["id"] for n in nodes if n["degree"] >= 3]}
