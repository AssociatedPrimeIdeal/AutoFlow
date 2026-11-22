"""Flow filtering across positive source labels, with physical topology guards."""

import hashlib
import json
import networkx as nx
import numpy as np

from ..core.models import GraphData, validate_cycle_cleanup_parameters
from .graph import _sample_graph_labels, graph_to_networkx


def _rank(network):
    return network.number_of_edges() - network.number_of_nodes() + nx.number_connected_components(network)


def _chains(network, ports):
    """Compress degree-2 runs, splitting at every protected interface port."""
    stops = set(ports) | {node for node, degree in network.degree() if degree != 2}
    seen, result = set(), []

    def walk(start, following):
        chain = [start, following]
        seen.add(tuple(sorted((start, following))))
        previous, current = start, following
        while current not in stops:
            others = sorted(node for node in network[current] if node != previous)
            if not others:
                break
            nxt = others[0]
            edge = tuple(sorted((current, nxt)))
            if edge in seen:
                break
            seen.add(edge)
            chain.append(nxt)
            previous, current = current, nxt
        return chain

    for start in sorted(stops & set(network)):
        for following in sorted(network[start]):
            if tuple(sorted((start, following))) not in seen:
                result.append(walk(start, following))
    for left, right in sorted(tuple(sorted(edge)) for edge in network.edges()):
        if (left, right) not in seen:
            result.append(walk(left, right))
    return result


def _connectivity_preserved(original_components, remaining, required_nodes, interface_ports):
    kept_nodes = set(remaining)
    if not required_nodes.issubset(kept_nodes):
        return False
    for component in original_components:
        kept = component & kept_nodes
        if not kept:
            continue
        if not nx.is_connected(remaining.subgraph(kept)):
            return False
        # A singleton port can still connect to protected cross-label edges.
        # A lone terminal endpoint without any retained edge is not a vessel
        # component and would disappear during graph compaction.
        if len(kept) == 1 and not kept.issubset(interface_ports):
            return False
    return True



def _chain_trial_preserves_connectivity(chain, remaining, required_nodes, interface_ports,
                                        original_components):
    """Check a degree-2 chain removal using its surviving attachment nodes.

    Previously accepted trials keep surviving components connected. Interior
    chain nodes have no other incident edges, so only the two attachments
    can become disconnected. Keep the full component check for an unexpected
    protected interior, and audit every complete label with it afterwards.
    """
    if required_nodes.intersection(chain[1:-1]):
        return _connectivity_preserved(original_components, remaining, required_nodes, interface_ports)
    attachments = {node for node in (chain[0], chain[-1]) if node in remaining}
    if len(attachments) == 2:
        left, right = attachments
        return nx.has_path(remaining, left, right)
    if len(attachments) == 1:
        node = next(iter(attachments))
        return remaining.degree(node) > 0 or node in interface_ports
    return True


def _evaluate_chain(chain, points, node_labels, flow, labels, mask, spacing, origin, threshold, iteration):
    from .graph_mask_flow import weighted_flow_direction

    curve = points[np.asarray(chain, dtype=int)]
    direction = weighted_flow_direction(curve, flow, labels, mask, spacing, origin, include_phase_score=True)
    score = direction["phase_flow_confidence"]
    available = direction["flow_signal_available"] and score is not None and np.isfinite(score)
    geometry = tuple(map(tuple, np.round(curve, 9)))
    geometry = min(geometry, geometry[::-1])
    chain_labels = sorted({int(node_labels[n]) for n in chain})
    record = {
        "audit_id": hashlib.sha256(json.dumps((chain_labels, geometry)).encode()).hexdigest()[:16],
        "label": chain_labels[0] if len(chain_labels) == 1 else 0,
        "source_labels": chain_labels, "cross_label": len(chain_labels) > 1,
        "removal_unit": "flow_inconsistent_path", "input_node_indices": list(chain),
        "points_mm": curve.tolist(), "length_mm": float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()),
        "direction_status": direction["flow_direction_status"],
        "direction_confidence": direction["flow_confidence"],
        "flow_C": float(score) if available else None,
        "flow_alignment": float(direction["flow_alignment"]) if direction["flow_alignment"] is not None else None, "flow_threshold": threshold,
        "flow_evidence": direction, "decision": "retained", "evaluation_pass": iteration,
        "reason": "flow_C_at_or_above_threshold" if available else "flow_signal_unavailable",
    }
    priority = (round(float(score), 12), geometry) if available and score < threshold else None
    return record, priority


def _try_remove_chain(current, chain, required, ports, components, node_labels, values, preserve, fixed):
    """Commit the trial or restore precisely the edges and nodes it used."""
    edges = list(zip(chain, chain[1:]))
    edge_data = [(a, b, dict(current[a][b])) for a, b in edges]
    current.remove_edges_from(edges)
    isolated = [n for n in set(chain) if current.degree(n) == 0 and n not in required]
    node_data = [(n, dict(current.nodes[n])) for n in isolated]
    current.remove_nodes_from(isolated)
    reason = ""
    used_fixed_route = False
    if preserve:
        if values.difference(int(node_labels[n]) for n in current):
            reason = "preserve_positive_label_coverage"
        elif not _chain_trial_preserves_connectivity(chain, current, required, ports, components):
            # Protected edges still physically connect their endpoints. Most trials
            # pass in the scored subgraph, so build the full view only on demand.
            used_fixed_route = bool(fixed.number_of_edges()) and _chain_trial_preserves_connectivity(
                chain, nx.compose(current, fixed), required, ports, components)
            if not used_fixed_route:
                reason = "preserve_component"
    if reason:
        current.add_nodes_from(node_data)
        current.add_edges_from(edge_data)
    return reason, used_fixed_route


def remove_intralabel_cycles(graph, segmentation_labels, spacing=(1, 1, 1), *,
                            support_mask=None, flow=None, temporal_mask=None, origin=(0, 0, 0),
                            flow_threshold=0.25, preserve_connectivity=True, flow_spacing=None,
                            native_labels=None, boundary_nodes=()):
    """Filter low-alignment physical chains, including positive cross-label edges.

    The historical function name is retained for callers. Unknown-label edges
    remain outside filtering. The default guard preserves connectivity within surviving physical
    components and positive-label presence. Guarded removals may trim a terminal or erase a whole component; all surviving nodes of each original component must remain mutually reachable.
    """
    threshold, preserve_connectivity = validate_cycle_cleanup_parameters(flow_threshold, preserve_connectivity)
    network = graph_to_networkx(graph)
    report = {"schema": "autoflow.flow_cycle_cleanup.v7", "connectivity_scope": "full_physical_graph", "status": "unchanged",
        "algorithm": "flow_alignment_filter", "sampling": "native_centerline_nearest", "flow_threshold": threshold,
        "score_aggregation": "sum_abs_per_phase",
        "preserve_connectivity": preserve_connectivity, "stage": "before_terminal_pruning",
        "policy": "all_positive_labels", "protect_original_endpoints": False, "cross_label_protection": False,
        "cycle_rank_before": int(_rank(network)), "cycle_rank_after": int(_rank(network)),
        "protected_edge_count": 0, "unknown_node_count": 0, "labels": [],
        "removed_paths": [], "rejected_paths": [], "path_evaluations": [], "protected_edges": [],
        "removed_edge_count": 0, "cross_label_candidate_edge_count": 0, "cross_label_removed_edge_count": 0,
        "chain_build_count": 0, "filter_pass_count": 0, "evaluated_path_count": 0, "candidate_count": 0, "flow_unavailable_path_count": 0,
        "original_endpoints_preserved": True, "interface_ports_preserved": True,
        "component_connectivity_preserved": True, "label_component_connectivity_preserved": True,
        "label_presence_preserved": True}
    if segmentation_labels is None:
        report.update(status="skipped", reason="label_volume_unavailable")
        return graph, report
    labels = np.asarray(segmentation_labels)
    if labels.ndim != 3:
        raise ValueError("Flow cleanup requires a 3-D label volume")
    points = np.asarray(graph.points, dtype=float)
    spacing = np.asarray(spacing, dtype=float).reshape(3)
    if not len(points) or not network.number_of_edges():
        return graph, report
    node_labels = _sample_graph_labels(points, labels, spacing, origin)
    # Only newly created mask-face endpoints may need attribution from the retained side.
    for node in boundary_nodes:
        if node_labels[node] == 0:
            for neighbor in network[node]:
                interior = points[node] + 1e-6 * (points[neighbor] - points[node])
                value = _sample_graph_labels([interior], labels, spacing, origin)[0]
                if value:
                    node_labels[node] = value
                    break
    report["unknown_node_count"] = int(np.count_nonzero(node_labels <= 0))
    local, protected, ports, label_ports = nx.Graph(), set(), set(), set()
    for left, right in sorted(tuple(sorted(edge)) for edge in network.edges()):
        a, b = int(node_labels[left]), int(node_labels[right])
        if a > 0 and b > 0:
            local.add_edge(left, right)
            if a != b:
                report["cross_label_candidate_edge_count"] += 1
                label_ports.update((left, right))
        else:
            protected.add((left, right));ports.update((left, right))
            report["protected_edges"].append({"points_mm": points[[left, right]].tolist(),
                "node_labels": [a, b], "decision": "retained", "reason": "unknown_label_edge"})
    report["protected_edge_count"] = len(protected)
    sample_spacing = spacing if flow_spacing is None else np.asarray(flow_spacing, float)
    if (native_labels is None and flow is not None and labels.shape == flow.shape[:3]
            and np.allclose(sample_spacing, spacing)):
        native_labels = labels
    fixed = network.edge_subgraph(protected)
    components = [part for part in nx.connected_components(network) if len(part) > 1
                  or any(network.degree(n) for n in part)]
    positive_components = list(nx.connected_components(local))
    required = ports.intersection(local)
    values = {int(node_labels[n]) for n in local}
    current = local.copy()
    removed_edges = set()
    active = {}
    while True:
        # Only identical node chains can reuse a score. In particular, the
        # former arms of a degree-three junction retire when its degree falls to two.
        report["chain_build_count"] += 1
        iteration = report["chain_build_count"]
        next_active = {}
        candidates = []
        for chain in _chains(current, ports):
            nodes = tuple(chain)
            key = min(nodes, nodes[::-1])
            if key in active:
                record, priority = active[key]
            else:
                record, priority = _evaluate_chain(chain, points, node_labels, flow, native_labels,
                    temporal_mask, sample_spacing, origin, threshold, iteration)
                report["path_evaluations"].append(record)
                report["evaluated_path_count"] += 1
                report["candidate_count"] += int(priority is not None)
                report["flow_unavailable_path_count"] += int(record["reason"] == "flow_signal_unavailable")
            next_active[key] = (record, priority)
            if priority is not None:
                candidates.append((priority, key, record))

        for key in active.keys() - next_active.keys():
            old_record = active[key][0]
            if old_record["decision"] != "removed":
                old_record.update(decision="superseded", reason="path_resegmented", superseded_pass=iteration)
        active = next_active
        if candidates:
            report["filter_pass_count"] += 1
        rejected = []
        for _, _, record in sorted(candidates, key=lambda item: item[:2]):
            chain = record["input_node_indices"]
            reason, used_fixed_route = _try_remove_chain(
                current, chain, required, ports, components, node_labels, values, preserve_connectivity, fixed)
            if reason:
                record["reason"] = reason
                rejected.append(record)
                continue
            record.update(decision="removed", reason="flow_C_below_threshold", removal_pass=iteration, alternate_route_uses_protected_edges=used_fixed_route)
            report["removed_paths"].append(record)
            removed_edges.update(tuple(sorted(edge)) for edge in zip(chain, chain[1:]))
            break  # Rebuild before considering the next deletion.
        else:
            report["rejected_paths"] = rejected
            break

    physical = nx.compose(current, fixed) if protected else current
    local_report = {
        "label": next(iter(values)) if len(values) == 1 else 0, "source_labels": sorted(values),
        "cycle_rank_before": int(_rank(local)), "component_count": len(positive_components),
        "removed_path_count": len(report["removed_paths"]), "rejected_path_count": len(report["rejected_paths"]),
    }
    erased = [part for part in components if part.isdisjoint(physical.nodes)]
    report["removed_component_count"] = len(erased)
    local_report.update(removed_component_count=len(erased), cycle_rank_after=int(_rank(current)),
        component_connectivity_preserved=_connectivity_preserved(components,physical,required,ports))
    report["labels"].append(local_report)
    if not removed_edges:
        if report["evaluated_path_count"] and report["flow_unavailable_path_count"]==report["evaluated_path_count"]:
            report.update(status="skipped",reason="flow_signal_unavailable")
        return graph,report
    retained = sorted(tuple(sorted(e)) for e in network.edges() if tuple(sorted(e)) not in removed_edges)
    used = sorted({n for e in retained for n in e}|{n for n,d in network.degree() if d==0})
    lookup={n:i for i,n in enumerate(used)}
    cleaned=GraphData(points=points[used].copy(),edges=np.asarray([[lookup[a],lookup[b]] for a,b in retained],int).reshape(-1,2))
    terminals={n for n,d in network.degree() if d==1}
    report.update(original_endpoints_preserved=terminals.issubset(used),interface_ports_preserved=label_ports.issubset(used),
        component_connectivity_preserved=bool(local_report["component_connectivity_preserved"]),
        label_presence_preserved=values.issubset({int(node_labels[n]) for n in used}))
    report["label_component_connectivity_preserved"] = all(
        not (set(part) & set(current)) or nx.is_connected(current.subgraph(set(part) & set(current)))
        for v in values for part in nx.connected_components(local.subgraph([n for n in local if node_labels[n] == v])))
    if not protected.issubset(retained) or not ports.issubset(used):
        raise RuntimeError("Flow filtering changed an unknown-label edge")
    if preserve_connectivity and (not report["component_connectivity_preserved"] or not report["label_presence_preserved"]):
        raise RuntimeError("Flow filtering violated a component or label-coverage guard")
    report.update(status="applied",removed_edge_count=len(removed_edges),
        cross_label_removed_edge_count=int(sum(node_labels[a]!=node_labels[b] for a,b in removed_edges)),
        cycle_rank_after=int(_rank(graph_to_networkx(cleaned))),input_point_count=len(points),output_point_count=len(used))
    return cleaned,report
