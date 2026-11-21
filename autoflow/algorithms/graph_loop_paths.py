"""Remove protected-scope loop arms after the threshold-based Flow-C pass."""

from collections import Counter

import networkx as nx
import numpy as np

from ..core.models import DEFAULT_LOOP_PATH_FLOW_THRESHOLD, GraphData
from ..task_control import check_cancelled
from .graph import _sample_graph_labels, graph_to_networkx
from .graph_cycles import _chains, _rank
from .graph_mask_flow import weighted_flow_direction


def resolve_loop_path_exclusions(label_map, excluded_names):
    """Expand artery families against the active label IDs."""
    names = {name.upper() for name in excluded_names}
    names.update(side + family for family in names & {"PCA", "MCA", "ACA"} for side in ("L", "R"))
    return {int(value) for name, value in label_map.items() if str(name).upper() in names and int(value) > 0}


def _edge(u, v):
    return (u, v) if u < v else (v, u)


def _cyclic_edges(graph):
    return {_edge(u, v) for u, v in graph.edges} - {_edge(u, v) for u, v in nx.bridges(graph)}


def remove_lowest_flow_loop_paths(graph, segmentation_labels, spacing=(1, 1, 1), *,
                                  flow=None, native_labels=None, temporal_mask=None,
                                  flow_spacing=None, excluded_labels=(),
                                  flow_threshold=DEFAULT_LOOP_PATH_FLOW_THRESHOLD,
                                  preserve_label_contacts=False):
    """Remove eligible complete cycle paths while preserving physical connectivity."""
    network = graph_to_networkx(graph)
    initial_rank = _rank(network)
    excluded = frozenset(int(value) for value in excluded_labels)
    report = {
        "schema": "autoflow.loop_path_cleanup.v1",
        "status": "unchanged",
        "stage": "after_flow_c_before_terminal_pruning",
        "excluded_labels": sorted(excluded),
        "flow_threshold": flow_threshold,
        "preserve_label_contacts": preserve_label_contacts,
        "cycle_rank_before": initial_rank,
        "cycle_rank_after": initial_rank,
        "removed_paths": [],
        "retained_reasons": {},
    }
    if not initial_rank:
        return graph, report
    if segmentation_labels is None or flow is None:
        report.update(status="skipped", reason="labels_or_flow_unavailable")
        return graph, report

    points = np.asarray(graph.points, float)
    labels = _sample_graph_labels(points, segmentation_labels, spacing)
    unknown = {_edge(u, v) for u, v in network.edges if labels[u] <= 0 or labels[v] <= 0}
    ports = {node for edge in unknown for node in edge}
    required = ports | {node for node, degree in network.degree if degree != 2}
    components = list(nx.connected_components(network))
    component = {node: index for index, part in enumerate(components) for node in part}
    excluded_edges = {_edge(u, v) for u, v in network.edges if labels[u] in excluded or labels[v] in excluded}

    def node_label(node):
        return component[node], int(labels[node])

    def contact(u, v):
        a, b = sorted((int(labels[u]), int(labels[v])))
        return (component[u], a, b) if a > 0 and a != b else None

    coverage = Counter(node_label(n) for n in network if labels[n] > 0)
    contacts = Counter()
    if preserve_label_contacts:
        contacts.update(item for u, v in network.edges if (item := contact(u, v)) is not None)
    expected_labels, expected_contacts = set(coverage), set(contacts)
    sample_spacing = spacing if flow_spacing is None else flow_spacing
    scores = {}

    cyclic = _cyclic_edges(network)
    while cyclic:
        check_cancelled()
        options, rejected = [], Counter()
        for chain in _chains(network, ports):
            edges = [_edge(u, v) for u, v in zip(chain, chain[1:])]
            if not all(edge in cyclic for edge in edges):
                continue
            # Exclusions protect whole chains. Only unknown-label ports split the
            # decomposition, so an allowed suffix of a mixed path is not cut.
            if excluded.intersection(labels[chain]):
                rejected["excluded_label"] += 1
                continue
            if any(edge in unknown for edge in edges):
                rejected["unknown_label"] += 1
                continue
            inner = set(chain[1:-1])
            ends = {chain[0], chain[-1]}
            if required.intersection(inner) or any(
                    network.degree(n) <= sum(n in edge for edge in edges) for n in ends):
                rejected["attachment_protection"] += 1
                continue
            lost_labels = Counter(node_label(n) for n in inner)
            if any(coverage[item] <= count for item, count in lost_labels.items()):
                rejected["last_source_label"] += 1
                continue
            lost_contacts = Counter()
            if preserve_label_contacts:
                lost_contacts.update(item for u, v in edges if (item := contact(u, v)) is not None)
                if any(contacts[item] <= count for item, count in lost_contacts.items()):
                    rejected["last_label_contact"] += 1
                    continue
            nodes = min(tuple(chain), tuple(reversed(chain)))
            if nodes not in scores:
                scores[nodes] = weighted_flow_direction(points[list(nodes)], flow, native_labels,
                                                        temporal_mask, sample_spacing)["flow_confidence"]
            score = scores[nodes]
            if score is None or not np.isfinite(score):
                rejected["flow_signal_unavailable"] += 1
                continue
            if flow_threshold is not None and score >= flow_threshold:
                rejected["at_or_above_flow_threshold"] += 1
                continue
            options.append((float(score), nodes, edges, inner, lost_labels, lost_contacts))
        if not options:
            report["retained_reasons"] = dict(rejected)
            break
        score, nodes, edges, inner, lost_labels, lost_contacts = min(options, key=lambda row: row[:2])
        network.remove_edges_from(edges)
        network.remove_nodes_from(inner)
        coverage.subtract(lost_labels)
        contacts.subtract(lost_contacts)
        report["removed_paths"].append({
            "decision": "removed",
            "reason": "lowest_flow_c_on_loop",
            "points_mm": points[list(nodes)].tolist(),
            "source_labels": sorted({int(labels[n]) for n in nodes}),
            "flow_confidence": score,
            "edge_count": len(edges),
        })
        cyclic = _cyclic_edges(network)

    if not report["removed_paths"]:
        return graph, report

    kept = set(network)
    remaining_edges = {_edge(u, v) for u, v in network.edges}
    if (not required <= kept or not (unknown | excluded_edges) <= remaining_edges
            or {frozenset(part) for part in nx.connected_components(network)}
            != {frozenset(part & kept) for part in components}
            or {node_label(n) for n in kept if labels[n] > 0} != expected_labels
            or (preserve_label_contacts and
                {c for u, v in network.edges if (c := contact(u, v)) is not None} != expected_contacts)):
        raise RuntimeError("Loop path cleanup violated a topology or label guard")
    used = np.asarray(sorted(kept), dtype=int)
    original_edges = np.asarray(graph.edges, dtype=int)
    keep = [_edge(u, v) in remaining_edges for u, v in original_edges]
    cleaned = GraphData(points=points[used].copy(), edges=np.searchsorted(used, original_edges[keep]))
    report.update(status="applied", cycle_rank_after=_rank(network))
    return cleaned, report
