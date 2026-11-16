"""Find a dominant straight run through same-label branch junctions."""

from collections import defaultdict

import numpy as np

from .label_trunks import COMPETING_SUPPORT_RATIO, MAX_COMPETING_NORMAL_ANGLE_DEG, LabelTrunks


def straight_trunk(branches, name, spec):
    ctx = branches.context
    branches.audit = []
    value = ctx.labels.get(name, int(name) if str(name).isdigit() else 0)
    rows = [r for r in branches.rows(value) if not r['closed'] and r['length_mm'] > 0]
    ports = defaultdict(list)
    directions = {}
    for index, row in enumerate(rows):
        for end, node in enumerate(row['nodes']):
            points = row['points'][::-1] if end else row['points']
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
            # Estimate the outgoing direction across a local lumen diameter.
            radius = ctx.trunk_radii(row['path_index'], points[:1])[0]
            probe = max(2 * radius, 2 * ctx.trunk_spacing.min())
            vector = np.array([np.interp(probe, arc, axis) for axis in points.T]) - points[0]
            port = (index, end)
            ports[node].append(port)
            directions[port] = vector / max(np.linalg.norm(vector), 1e-12)

    straight = np.cos(np.deg2rad(MAX_COMPETING_NORMAL_ANGLE_DEG))
    partners = {}
    for group in ports.values():
        for port in group:
            scores = sorted(((-np.dot(directions[port], directions[q]), q) for q in group if q != port), reverse=True)
            if scores and scores[0][0] >= straight and (len(scores) == 1 or not np.isclose(scores[0][0], scores[1][0])):
                partners[port] = scores[0][1]
    links = {p: q for p, q in partners.items() if partners.get(q) == p}

    # Every mutual continuation has at most one neighbour at either end.
    # A closed chain has no identifiable middle and is never traversed.
    routes = []
    visited = set()
    for port in directions:
        if port in links or port[0] in visited:
            continue
        chain = []
        support = length = 0.
        start = rows[port[0]]['points'][-1 if port[1] else 0]
        while port is not None:
            index, end = port
            row = rows[index]
            visited.add(index)
            chain.append(dict(path_index=row['path_index'], span=dict(row['span']), reverse=bool(end)))
            length += row['length_mm']
            support += row['support_mm3']
            finish = row['points'][0 if end else -1]
            port = links.get((index, 1-end))
        straightness = min(1., float(np.linalg.norm(finish-start) / length))
        if straightness > 0:
            routes.append(dict(chain=chain, anchor_nodes=[], boundary_path_indices=[],
                route_path_indices=[arm['path_index'] for arm in chain],
                selection_scope='label', trunk_route_schema='autoflow.straight_label_trunk.v1',
                trunk_length_mm=length, trunk_support_mm3=support,
                trunk_straightness=straightness, trunk_score_mm3=support*straightness**2))

    routes.sort(key=lambda r: -r['trunk_score_mm3'])
    branches.audit.append({'candidates': [{k: r[k] for k in ('route_path_indices','trunk_score_mm3','trunk_straightness')}
                                          for r in routes]})
    if not routes:
        return [], 'no_label_trunk'
    best = routes[0]
    geometry = LabelTrunks(ctx)
    for other in routes[1:]:
        if other['trunk_score_mm3'] < COMPETING_SUPPORT_RATIO * best['trunk_score_mm3']:
            break
        first = geometry.targets(best, spec, with_normals=True)
        second = geometry.targets(other, spec, with_normals=True)
        if first is None or second is None:
            return [], 'ambiguous_label_trunk'
        distance = np.linalg.norm(first[0]-second[0], axis=1)
        angles = np.degrees(np.arccos(np.clip(np.abs(np.sum(first[1]*second[1], axis=1)), 0., 1.)))
        radii = ctx.trunk_radii(best['chain'][0]['path_index'], first[0])
        if np.any(distance > np.maximum(2*ctx.trunk_spacing.max(), radii)) or np.any(angles > MAX_COMPETING_NORMAL_ANGLE_DEG):
            return [], 'ambiguous_label_trunk'
    return [best], ''

