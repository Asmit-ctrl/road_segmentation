"""Candidate generation, Path GNN, and counterfactual utility scoring."""
from types import SimpleNamespace
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import route_through_array
from skimage.morphology import skeletonize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
import torch
from torch import nn
from torch.nn import functional as F
from . import legacy_router as ROUTER
from .scratch_models import SIZE

STEPS = 24
STRUCTURE = STRUCT = np.ones((3,3),dtype=bool)
base = SimpleNamespace(skeletonize=skeletonize, ndi=ndi)
path = SimpleNamespace(BUDGET=16)
def resample_path(path,count=16):
    path=np.asarray(path,np.float32)
    distance=np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
    if distance[-1]==0:return np.repeat(path[:1],count,axis=0)
    positions=np.linspace(0,distance[-1],count)
    return np.stack([np.interp(positions,distance,path[:,axis]) for axis in (0,1)],axis=1).astype(np.float32)

def existing_edges(seed,points,limit=128):
    if len(points)<2:return []
    labels,_=ndi.label(seed,np.ones((3,3)))
    tree=cKDTree(points);pairs=set();routes=[]
    for index,point in enumerate(points):
        _,neighbours=tree.query(point,k=min(9,len(points)))
        for other in np.atleast_1d(neighbours):
            if other==index:continue
            pair=tuple(sorted((index,int(other))))
            if pair in pairs:continue
            pairs.add(pair);end=points[int(other)]
            if labels[tuple(point)]==0 or labels[tuple(point)]!=labels[tuple(end)]:continue
            vertical_start=max(0,min(point[0],end[0])-16);vertical_end=min(seed.shape[0],max(point[0],end[0])+17)
            horizontal_start=max(0,min(point[1],end[1])-16);horizontal_end=min(seed.shape[1],max(point[1],end[1])+17)
            crop=seed[vertical_start:vertical_end,horizontal_start:horizontal_end]
            route,_=route_through_array(np.where(crop,1.,1e6),tuple(point-[vertical_start,horizontal_start]),tuple(end-[vertical_start,horizontal_start]),fully_connected=True)
            path=np.asarray(route,np.int32)+[vertical_start,horizontal_start]
            if not seed[path[:,0],path[:,1]].all():continue
            routes.append((pair,path))
            if len(routes)>=limit:return routes
    return routes

def junction_paths(probability, seed, junction, existing, settings):
    """Route a bounded set of extra endpoint-to-centerline proposals."""
    skeleton = base.skeletonize(seed)
    points = np.argwhere(skeleton)
    if not len(points):
        return [], []
    maxima = (junction == base.ndi.maximum_filter(junction, size=5)) & (junction >= .5)
    peaks = np.argwhere(maxima)
    peaks = sorted(peaks, key=lambda p: -junction[tuple(p)])[:32]
    if not peaks:
        return [], []
    distance, index = cKDTree(points).query(np.asarray(peaks) * 4 + 1.5)
    anchors = np.unique(points[index[distance <= 8]], axis=0)
    if not len(anchors):
        return [], []
    degree = base.ndi.convolve(skeleton.astype(np.uint8), np.ones((3, 3), np.uint8),
                               mode='constant') - skeleton
    tips = np.argwhere(skeleton & (degree == 1))
    if len(tips) > settings.max_endpoints:
        tips = tips[np.linspace(0, len(tips) - 1, settings.max_endpoints).astype(int)]
    components = base.ndi.label(seed, np.ones((3, 3)))[0]
    width = 2 * base.ndi.distance_transform_edt(seed)
    seen = {tuple(sorted((tuple(path[0]), tuple(path[-1])))) for path in existing}
    proposals = []
    for tip in tips:
        tangent = ROUTER._outward_tangent(skeleton, tip)
        distances = np.linalg.norm(anchors - tip, axis=1)
        for i in np.argsort(distances, kind='stable')[:4]:
            anchor, gap = anchors[i], distances[i]
            if not settings.min_gap <= gap <= settings.max_gap:
                continue
            a, b = tuple(tip), tuple(anchor)
            pair = tuple(sorted((a, b)))
            if components[a] == components[b] or pair in seen:
                continue
            direction = (anchor - tip) / gap
            alignment = float(tangent @ direction)
            if alignment < .15:
                continue
            seen.add(pair)
            proposals.append((gap, a, b, alignment, direction))
    paths, features = [], []
    for gap, a, b, alignment, direction in sorted(proposals, key=lambda p: p[:3])[:32]:
        padding = int(ROUTER._cfg(settings, 'route_padding', 12))
        y0, x0 = np.maximum(np.minimum(a, b) - padding, 0)
        y1, x1 = np.minimum(np.maximum(a, b) + padding + 1, probability.shape)
        if (y1 - y0) * (x1 - x0) > settings.max_route_roi_pixels:
            continue
        p = probability[y0:y1, x0:x1]
        low = float(ROUTER._cfg(settings, 'low_evidence_probability', .15))
        origin = np.array([y0, x0])
        route, cost = ROUTER.route_through_array(.05 + (1 - p) ** 2 + 2 * (p < low),
                                                tuple(a - origin), tuple(b - origin),
                                                fully_connected=True, geometric=True)
        path = np.asarray(route, dtype=np.int32) + origin
        yx = tuple(path.T)
        missing = ~seed[yx]
        if not missing.any():
            continue
        evidence = probability[yx][missing]
        length = ROUTER._path_length(path)
        is_tip = degree[b] == 1
        end_alignment = float(ROUTER._outward_tangent(skeleton, b) @ -direction) if is_tip else 1.
        geometry = [evidence.mean(), evidence.min(), (evidence < low).mean(), gap,
                    alignment, end_alignment, cost / length, length / gap, width[a], width[b],
                    missing.mean(), probability[yx].mean(), float(is_tip)]
        if ROUTER._plausible({'features': geometry}, settings):
            paths.append(path)
            features.append(geometry)
    return paths, features

def expanded_paths(probability, seed, existing):
    """Extend tip proposals with evidence-ranked links to other road segments."""
    skeleton = base.skeletonize(seed)
    degree = ndi.convolve(skeleton.astype(np.uint8), STRUCTURE.astype(np.uint8), mode='constant') - skeleton
    points = np.argwhere(skeleton)
    if not len(points):
        return [], []
    components = ndi.label(seed, STRUCTURE)[0]
    width = 2 * ndi.distance_transform_edt(seed)
    seen = {tuple(sorted((tuple(p[0]), tuple(p[-1])))) for p in existing}
    tips = np.argwhere(skeleton & (degree == 1))
    tips = tips[np.linspace(0, len(tips) - 1, min(96, len(tips))).astype(int)] if len(tips) else tips
    anchors = points[::3]
    tree = cKDTree(anchors)
    ranked = []
    for tip in tips:
        start = tuple(tip)
        tangent = ROUTER._outward_tangent(skeleton, tip)
        matches = anchors[tree.query_ball_point(tip, 64)]
        if not len(matches):
            continue
        displacement = matches - tip
        distances = np.linalg.norm(displacement, axis=1)
        alignment = displacement @ tangent / np.maximum(distances, 1)
        valid = (distances >= 6) & (alignment >= .25)
        valid &= components[tuple(matches.T)] != components[start]
        matches, distances, alignment = matches[valid], distances[valid], alignment[valid]
        if not len(matches):
            continue
        trace = np.rint(tip + np.linspace(0, 1, 16)[None, :, None] * (matches - tip)[:, None]).astype(int)
        evidence = probability[tuple(trace.transpose(2, 0, 1))].mean(1)
        score = evidence + .22 * alignment - .0015 * distances
        chosen = []
        for j in np.argsort(-score, kind='stable'):
            end = tuple(matches[j])
            if tuple(sorted((start, end))) in seen:
                continue
            if any(np.linalg.norm(matches[j] - previous) < 12 for previous in chosen):
                continue
            chosen.append(matches[j])
            ranked.append((len(chosen), -score[j], start, end, distances[j], alignment[j]))
            if len(chosen) == 2:
                break
    paths, geometry = [], []
    for _, _, start, end, gap, alignment in sorted(ranked)[:64]:
        key = tuple(sorted((start, end)))
        if key in seen:
            continue
        origin = np.maximum(np.minimum(start, end) - 14, 0)
        stop = np.minimum(np.maximum(start, end) + 15, SIZE)
        ys, xs = (slice(a, b) for a, b in zip(origin, stop))
        patch = probability[ys, xs]
        route, cost = ROUTER.route_through_array(
            .05 + (1 - patch) ** 2 + (patch < .12), tuple(start - origin),
            tuple(end - origin), fully_connected=True, geometric=True,
        )
        path = np.asarray(route, dtype=np.int32) + origin
        yx = tuple(path.T)
        missing = ~seed[yx]
        length = ROUTER._path_length(path)
        if not missing.any() or length > 1.65 * gap:
            continue
        evidence = probability[yx][missing]
        is_tip = degree[end] == 1
        end_alignment = float(ROUTER._outward_tangent(skeleton, end) @ ((np.array(start) - end) / gap)) if is_tip else 1.
        paths.append(path)
        geometry.append([evidence.mean(), evidence.min(), (evidence < .15).mean(), gap,
                         alignment, end_alignment, cost / length, length / gap, width[start],
                         width[end], missing.mean(), probability[yx].mean(), float(is_tip)])
        seen.add(key)
    return paths, geometry

def sample(map_, points):
    grid = torch.from_numpy((points[..., ::-1].copy() + .5) * (2 / SIZE) - 1).float()
    return F.grid_sample(map_.float(), grid[None], align_corners=False,
                         padding_mode='border')[0].permute(1, 2, 0).contiguous()

class PathGraph(nn.Module):
    def __init__(self, scales):
        super().__init__()
        self.scales = scales
        self.node = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 48), nn.GELU())
        self.scales_project = nn.ModuleList(nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 24), nn.GELU())
                                           for c in (48, 96, 192))
        self.scale_gate = nn.Sequential(nn.Linear(20 + 13, 32), nn.GELU(), nn.Linear(32, 3))
        self.sequence = nn.Sequential(nn.Conv1d(44, 48, 5, padding=2), nn.GELU(),
                                      nn.Conv1d(48, 48, 3, padding=1), nn.GELU())
        self.edge = nn.Sequential(nn.Linear(48 + 13, 48), nn.GELU())
        self.observed = nn.Parameter(torch.zeros(1, 48))
        self.messages = nn.ModuleList(nn.Sequential(nn.Linear(144, 48), nn.GELU(), nn.Linear(48, 48))
                                      for _ in range(2))
        self.updates = nn.ModuleList(nn.Sequential(nn.Linear(96, 48), nn.GELU(), nn.LayerNorm(48))
                                     for _ in range(2))
        self.score = nn.Sequential(nn.Linear(144, 48), nn.GELU(), nn.Dropout(.15), nn.Linear(48, 1))

    def forward(self, graph):
        nodes = self.node(graph['nodes'].float())
        geometry = graph['geometry']
        if self.scales:
            local = graph['local'].float()
            weights = self.scale_gate(torch.cat((local.mean(1), geometry), dim=-1))[:, list(self.scales)]
            weights = weights.softmax(-1)
            projected = [self.scales_project[index](graph['levels'][index].float()) for index in self.scales]
            fused = (torch.stack(projected, dim=-1) * weights[:, None, None]).sum(-1)
            sequence = torch.cat((local, fused), dim=-1).transpose(1, 2)
            path = .5 * (self.sequence(sequence).mean(-1) + self.sequence(sequence.flip(-1)).mean(-1))
        else:
            path = nodes.new_zeros((len(geometry), 48))
        encoded = self.edge(torch.cat((geometry, path), dim=-1))
        # Rejected geometric proposals never act as message-passing links.
        active = graph['usable']
        edges = torch.cat((graph['edges'][active], graph['observed']))
        a, b = edges.T
        contexts = torch.cat((encoded[active], self.observed.expand(len(graph['observed']), -1)))
        senders, recipients = torch.cat((a, b)), torch.cat((b, a))
        count = nodes.new_zeros((len(nodes), 1)).index_add_(0, recipients, nodes.new_ones((len(recipients), 1)))
        for message, update in zip(self.messages, self.updates):
            values = message(torch.cat((nodes[senders], nodes[recipients], contexts.repeat(2, 1)), dim=-1))
            incoming = torch.zeros_like(nodes).index_add_(0, recipients, values)
            nodes = nodes + update(torch.cat((nodes, incoming / count.clamp_min(1)), dim=-1))
        a, b = graph['edges'].T
        return self.score(torch.cat((nodes[a] + nodes[b], (nodes[a] - nodes[b]).abs(), encoded), dim=-1)).flatten()

def move_tokens(graph, device, scales):
    return {key: ([v.to(device) if index in scales else v for index, v in enumerate(value)]
                  if key == 'levels' else value.to(device)) for key, value in graph.items()}

def candidate_pixels(path):
    cross = np.array([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]])
    points = np.clip((path[:, None] + cross).reshape(-1, 2), 0, SIZE - 1)
    return np.unique(points[:, 0] * SIZE + points[:, 1])

def prepare_tokens(item, count, rgb, levels):
    paths = [p.numpy() for p in item['paths'][:count]]
    endpoints = np.array([[p[0], p[-1]] for p in paths])
    nodes, inverse = np.unique(endpoints.reshape(-1, 2), axis=0, return_inverse=True)
    edges = inverse.reshape(-1, 2)
    observed = existing_edges(item['seed'].numpy(), nodes, limit=64)
    neighbors = np.asarray([edge for edge, _ in observed], dtype=np.int64).reshape(-1, 2)
    center = np.stack([resample_path(p, STEPS) for p in paths])
    tangent = np.gradient(center, axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-6)
    normal = tangent[..., [1, 0]] * [-1, 1]
    probability = item['probability']
    gy, gx = np.gradient(ndi.gaussian_filter(probability.numpy(), 1.5))
    energy = ndi.gaussian_filter(gx**2 + gy**2, 2) + 1e-6
    axis = np.stack([ndi.gaussian_filter(gy**2 - gx**2, 2) / energy,
                     ndi.gaussian_filter(-2 * gx * gy, 2) / energy])
    image = torch.cat([rgb, probability[None], torch.from_numpy(axis)], dim=0)[None]
    local = sample(image, np.concatenate((center, center - 3 * normal, center + 3 * normal), axis=1))
    middle, left, right = local.split(STEPS, dim=1)
    dy, dx = torch.from_numpy(tangent).unbind(-1)
    direction = torch.stack((dx.square() - dy.square(), 2 * dx * dy), dim=-1).float()
    visual = torch.cat((middle, (left + right) * .5, (left - right).abs(), direction), dim=-1)
    geometry = item['geometry'][:count].clone()
    # Symmetric pair features preserve predictions under endpoint reversal.
    for left_index, right_index in ((4, 5), (8, 9)):
        left, right = geometry[:, left_index].clone(), geometry[:, right_index].clone()
        geometry[:, left_index], geometry[:, right_index] = (left + right) * .5, (left - right).abs()
    # Legacy and added geometries store an endpoint type with different conventions.
    # Use an independently computed, symmetric endpoint statistic instead.
    skeleton = base.skeletonize(item['seed'].numpy())
    degree = ndi.convolve(skeleton.astype(np.uint8), STRUCTURE.astype(np.uint8), mode='constant') - skeleton
    geometry[:, 12] = torch.from_numpy((degree[tuple(endpoints.transpose(2, 0, 1))] == 1).mean(1)).float()
    packed = dict(nodes=sample(levels[0], nodes[:, None])[:, 0].half(),
                  levels=[sample(level, center).half() for level in levels],
                  local=visual.half(), geometry=geometry, edges=torch.from_numpy(edges),
                  observed=torch.from_numpy(neighbors), target=item['target'][:count],
                  usable=item['usable'][:count], precision=item['precision'][:count])
    return packed

def edge_features(graph, scores):
    edges = graph['edges'].numpy()
    observed = graph['observed'].numpy()
    degree = np.bincount(observed.ravel(), minlength=len(graph['nodes']))
    alternatives = np.bincount(edges[graph['usable'].numpy()].ravel(), minlength=len(degree))
    local = graph['local'].numpy().astype(np.float32)
    alignment = (local[:, :, 4:6] * local[:, :, -2:]).sum(-1)
    return np.column_stack((scores, graph['geometry'].numpy(), local.mean(1), local.std(1),
                            local[:, :, 3].min(1), alignment.mean(1), alignment.min(1),
                            degree[edges].min(1), degree[edges].max(1),
                            alternatives[edges].min(1), alternatives[edges].max(1)))

def footprint_components(labels, pixels):
    y, x = np.unravel_index(pixels, labels.shape)
    h, w = labels.shape
    neighbors = [labels[np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)]
                 for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    return set(np.unique(neighbors)) - {0}

def joined(mask, reference):
    points, pairs, _ = reference
    labels = ndi.label(mask, STRUCT)[0][tuple(points.T)]
    left, right = labels[pairs.T]
    return (left > 0) & (left == right)

def pair_labels(truth):
    coords=np.argwhere(skeletonize(truth))
    if not len(coords):return coords,np.empty((0,2),int),np.empty(0,bool)
    coords=coords[::max(1,int(np.ceil(len(coords)/256)))]
    pairs=cKDTree(coords).query_pairs(96,output_type='ndarray')
    pairs=pairs[np.linalg.norm(coords[pairs[:,0]]-coords[pairs[:,1]],axis=1)>=24]
    gt=ndi.label(truth,np.ones((3,3)))[0][tuple(coords.T)]
    return coords,pairs,gt[pairs[:,0]]==gt[pairs[:,1]]

def train(table, weighted):
    x, y, scores, approved, _ = table
    harm = y[:, 2] > 0
    weights = np.ones(len(x))
    if weighted:
        weights[harm] += np.log1p(y[harm, 2]) / 3
        weights[harm & (scores >= .625)] *= 2
        weights[harm & approved] *= 3
    settings = dict(max_iter=120, max_leaf_nodes=15, min_samples_leaf=25,
                    l2_regularization=3, random_state=42, early_stopping=False)
    return dict(
        pixel=HistGradientBoostingRegressor(**settings).fit(x, 1000 * y[:, 0]),
        recovery=HistGradientBoostingRegressor(**settings).fit(x, np.log1p(y[:, 1])),
        harm=HistGradientBoostingClassifier(**settings).fit(x, harm, sample_weight=weights),
        severity=HistGradientBoostingRegressor(**settings).fit(
            x[harm], np.log1p(y[harm, 2]), sample_weight=weights[harm]))

def predict(models, x):
    pixel = models['pixel'].predict(x) / 1000
    recovery = np.maximum(0, np.expm1(models['recovery'].predict(x)))
    probability = models['harm'].predict_proba(x)[:, 1]
    severity = np.maximum(1, np.expm1(models['severity'].predict(x)))
    if 'calibrator' in models:
        probability = models['calibrator'].predict(probability)
    return pixel, recovery, probability, severity

def ranked(scores, prediction):
    pixel, recovery, probability, severity = prediction
    cost = probability * severity
    return dict(score=scores, pixel=pixel, recovery=recovery,
                risk=scores * (1 - probability) / (1 + cost),
                utility=pixel / .005 + np.log1p(recovery) - np.log1p(cost)), cost

def select(policy, scores, ranking, cost):
    arm, floor, cap = policy
    valid = scores >= floor
    if cap is not None:
        # Per-route risk-cost cap. Combined mask damage is measured during calibration.
        valid &= cost <= cap
    if arm in ('pixel', 'recovery', 'utility'):
        valid &= ranking[arm] > 0
    candidates = np.flatnonzero(valid)
    return tuple(sorted(candidates[np.argsort(-ranking[arm][candidates], kind='stable')[:path.BUDGET]]))

def render(seed, routes, indices):
    mask = seed.copy()
    for i in indices:
        mask.ravel()[routes[i]['wide']] = True
    return mask

def safety_features(seed, paths):
    labels = ndi.label(seed,STRUCT)[0]
    distance, nearest = ndi.distance_transform_edt(~seed,return_indices=True)
    skeleton = skeletonize(seed)
    degree = ndi.convolve(skeleton.astype(np.uint8),STRUCT.astype(np.uint8))-skeleton
    rows = []
    for route in paths:
        center = np.unique(np.ravel_multi_index(route.T,seed.shape)); wide = candidate_pixels(route)
        ends = route[[0,-1]]; end_ok = distance[tuple(ends.T)]<=4
        end_labels = labels[tuple(nearest[:,ends[:,0],ends[:,1]])]
        intended = set(end_labels[end_ok])-{0}
        contacts = footprint_components(labels,wide); narrow = footprint_components(labels,center)
        inside = route[5:-5]
        rows.append([len(contacts),len(narrow),len(contacts-intended),len(narrow-intended),
            int(end_ok.sum()),float(distance[tuple(ends.T)].max()),
            float(seed[tuple(inside.T)].mean()) if len(inside) else 0.,
            int((degree[tuple(inside.T)]>=3).sum()) if len(inside) else 0,
            float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum()/max(1,np.linalg.norm(ends[0]-ends[1])))])
    return np.asarray(rows,np.float32)
