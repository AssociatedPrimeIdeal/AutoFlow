"""Resolve PCA entries from the BA route, ipsilateral ICA, or measured inflow."""
from collections import defaultdict

import networkx as nx
import numpy as np


def enumerate_ba_entries(branches, value):
    from .planes import _sample_path_labels

    context = branches.context
    ba = context.labels.get("BA")
    if ba is None:
        return [], "ba_root_not_found"

    def graph_point(path, sample):
        if sample == 0:
            return context.edges[path][0]
        if sample == len(context.paths[path]) - 1:
            return context.edges[path][1]
        return ("sample", path, sample)

    network = nx.MultiGraph()
    sampled = {}
    positions = {}
    node_ports = defaultdict(set)
    terminal_arrivals = defaultdict(list)
    for path, (first, last) in context.edges.items():
        points, arc = context.paths[path], context.cums[path]
        if context.trunk_segmentation is None:
            labels = np.zeros(len(points), dtype=int)
            for (index, label), spans in context.spans.items():
                if index == path:
                    for span in spans:
                        labels[span["sample_start"]:span["sample_end"] + 1] = label
        else:
            labels = _sample_path_labels(points, context.trunk_segmentation,
                                         context.trunk_spacing, context.trunk_origin)
        sampled[path] = labels
        limits = np.flatnonzero(np.diff(np.r_[False, labels == ba, False]))
        for lo, stop in limits.reshape(-1, 2):
            hi = stop - 1
            u, v = graph_point(path, lo), graph_point(path, hi)
            positions[u], positions[v] = points[lo], points[hi]
            node_ports[u].add(path)
            node_ports[v].add(path)
            network.add_edge(u, v, path_index=path, weight=float(arc[hi] - arc[lo]))
        # The node's lone sample may carry the target label when the
        # BA-labelled incoming arm reaches a PCA-only outgoing arm.
        for node, endpoint, inside in ((first, 0, 1), (last, len(points) - 1, len(points) - 2)):
            if labels[endpoint] == value and labels[inside] == ba:
                gap = abs(float(arc[endpoint] - arc[inside]))
                terminal_arrivals[node].append((graph_point(path, inside), gap, path))
    if not positions:
        return [], "ba_root_not_found"

    lowest = min(point[2] for point in positions.values())
    roots = [node for node, point in positions.items() if abs(point[2] - lowest) <= 1e-6]
    branches.audit.append({"ba_root_fh_mm": float(lowest),
                           "ba_root_points_mm": [positions[node].tolist() for node in roots]})
    distances, routes = nx.multi_source_dijkstra(network, roots, weight="weight")
    candidates = []
    for row in branches.rows(value):
        path = row["path_index"]
        span = row["span"]
        points, arc, labels = context.paths[path], context.cums[path], sampled[path]
        for reverse, sample in enumerate((span["sample_start"], span["sample_end"])):
            adjacent = sample + (1 if reverse else -1)
            arrivals = []
            if 0 <= adjacent < len(points) and labels[adjacent] == ba:
                node = graph_point(path, adjacent)
                length = abs(float(arc[sample] - arc[adjacent])) / 2
                arrivals.append((node, length, path, adjacent))
            elif not 0 <= adjacent < len(points):
                node = graph_point(path, sample)
                arrivals.extend((node, 0., port, None) for port in node_ports[node] - {path})
                arrivals.extend((origin, length, port, None)
                                for origin, length, port in terminal_arrivals[node] if port != path)
            reachable = [(distances[node] + extra, node, port, nearby)
                         for node, extra, port, nearby in arrivals if node in distances]
            if not reachable:
                continue
            distance, approach, reference_path, nearby = min(reachable, key=lambda arrival: (arrival[0], arrival[2]))
            point = points[sample] if nearby is None else (points[sample] + points[nearby]) / 2
            route = routes[approach]
            route_paths = [min(network[u][v].values(), key=lambda edge: (edge["weight"], edge["path_index"]))
                           ["path_index"] for u, v in zip(route, route[1:])]
            ba_paths = list(dict.fromkeys([*route_paths, reference_path]))
            choice = branches.selection(row, reverse=bool(reverse))
            if nearby is not None:
                choice["chain"][0]["entry_neighbour"] = int(nearby)
            kind = "ba_pca_shared_node" if nearby is None else "ba_pca_path_boundary"
            choice.update(
                connection_kind=kind, connected_labels=[int(ba), value], reference_labels=["BA"],
                branch_entry_point_mm=point.tolist(), branch_ba_distance_mm=float(distance),
                branch_ba_route_path_indices=ba_paths, branch_ba_root_point_mm=positions[route[0]].tolist(),
                anchor_nodes=([context.node_record(graph_point(path, sample))] if nearby is None else []),
                boundary_path_indices=sorted({reference_path, path}),
            )
            candidates.append(choice)
    branches.audit.append({"ba_pca_entries": [
        {"path_index": row["branch_path_index"], "segment_index": row["branch_segment_index"],
         "entry_mm": row["branch_entry_point_mm"], "connection_kind": row["connection_kind"],
         "ba_distance_mm": row["branch_ba_distance_mm"],
         "ba_route_path_indices": row["branch_ba_route_path_indices"]}
        for row in candidates
    ]})
    if not candidates:
        return [], "ba_pca_entry_unreachable"
    return candidates, ""


def shortest_ba_pca_entry(branches, value):
    candidates, reason = enumerate_ba_entries(branches, value)
    if not candidates:
        return [], reason
    shortest = min(row["branch_ba_distance_mm"] for row in candidates)
    selected = [row for row in candidates if abs(row["branch_ba_distance_mm"] - shortest) <= 1e-6]
    return (selected, "") if len(selected) == 1 else ([], "ambiguous_ba_pca_entry")


def independent_pca_inlet(branches, name, value, spec):
    rows = branches.rows(value)
    effective = dict(spec, anchor="flow_inlet_branch", fraction_reference="flow_start")
    provenance = dict(placement_spec=effective, branch_selection_anchor="flow_inlet_branch")
    candidates = branches._flow_endpoint_choices(rows, True, provenance)
    reason = ("flow_direction_unavailable" if rows and not any(row["flow_sign"] in (-1, 1) for row in rows)
              else "flow_endpoint_branch_not_found")
    return _select_medial_entry(branches, name, candidates, "flow_inlet", reason, independent=True)


def medial_pca_entry(branches, name, value, spec):
    candidates, reason = enumerate_ba_entries(branches, value)
    source = "ba_route"
    if not candidates and spec.get("connection_fallback") == "flow_endpoint":
        parents = ("LICA", "LCarotid") if name == "LPCA" else ("RICA",)
        candidates, _ = branches.references(name, value, dict(
            spec, anchor="label_reference_branch", path_selection="all",
            reference_labels=parents, _topological_only=True,
        ))
        source = "ipsilateral_ica"
        if candidates:
            for candidate in candidates:
                candidate.update(connection_fallback=True, requested_anchor=spec["anchor"], fallback_reason=reason)
        else:
            source = "flow_inlet"
            effective = dict(spec, anchor="flow_inlet_branch", path_selection="unique", fraction_reference="flow_start")
            provenance = dict(placement_spec=effective, connection_fallback=True, requested_anchor=spec["anchor"],
                              fallback_reason=reason, fallback_endpoint="flow_start",
                              branch_selection_anchor="flow_inlet_branch")
            rows = branches.rows(value)
            candidates = branches._flow_endpoint_choices(rows, True, provenance)
            reason = ("flow_direction_unavailable" if rows and not any(row["flow_sign"] in (-1, 1) for row in rows)
                      else "flow_endpoint_branch_not_found")
    return _select_medial_entry(branches, name, candidates, source, reason)


def _select_medial_entry(branches, name, candidates, source, reason, *, independent=False):
    from .pca_skeleton import medial_coordinate

    if not candidates:
        return [], reason

    for candidate in candidates:
        anchor_nodes = candidate["anchor_nodes"]
        point = candidate.get("branch_entry_point_mm")
        if point is None:
            point = anchor_nodes[0]["point_mm"] if anchor_nodes else candidate["branch_start_point_mm"]
        candidate["branch_entry_point_mm"] = point

    def rank(candidate):
        tie_break = (-candidate["branch_length_mm"] if independent
                     else candidate.get("branch_ba_distance_mm", float("inf")))
        return round(medial_coordinate(name, candidate["branch_entry_point_mm"][0]), 5), round(tie_break, 6)

    best = min(rank(candidate) for candidate in candidates)
    winners = [candidate for candidate in candidates if rank(candidate) == best]
    selected = winners[0] if len(winners) == 1 else None
    branches.audit.append({"medial_entry": {
        "source": source,
        "selected_path": selected["branch_path_index"] if selected is not None else None,
        "candidates": [{"path_index": candidate["branch_path_index"],
                        "segment_index": candidate["branch_segment_index"],
                        "point_mm": candidate["branch_entry_point_mm"],
                        "ba_distance_mm": candidate.get("branch_ba_distance_mm")}
                       for candidate in candidates],
    }})
    if selected is None:
        return [], "ambiguous_label_branch" if independent else "ambiguous_ba_pca_entry"
    selected.update(path_selection="medial_pca_entry", branch_pca_entry_source=source)
    return [selected], ""
