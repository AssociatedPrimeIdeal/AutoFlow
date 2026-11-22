import networkx as nx
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from ..core.models import GraphData, validate_graph_connectivity


def _sample_graph_labels(points, segmentation_labels, spacing, origin=(0, 0, 0)):
    """Sample known source labels; outside/background stays unknown (zero)."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    labels = np.asarray(segmentation_labels)
    if labels.ndim != 3:
        raise ValueError("Graph label attribution requires a 3-D label volume")
    voxels = np.rint((points - np.asarray(origin)) / np.asarray(spacing)).astype(int)
    inside = np.all((voxels >= 0) & (voxels < np.asarray(labels.shape)), axis=1)
    result = np.zeros(len(points), dtype=np.int64)
    result[inside] = labels[tuple(voxels[inside].T)]
    return result


def _edge_is_in_label(points, label, segmentation_labels, spacing, origin=(0, 0, 0)):
    """Reject another positive label along an existing graph connection.

    Callers require positive, equal endpoint labels. Background sampled between
    diagonal voxel neighbors does not turn that existing digital edge into a
    new label interface; no edge is added across a gap by this attribution.
    """
    points = np.asarray(points, dtype=float)
    count = max(3, int(np.ceil(np.max(np.abs((points[1] - points[0]) / spacing)) * 4)) + 1)
    samples = points[0] + np.linspace(0., 1., count)[:, None] * (points[1] - points[0])
    values = _sample_graph_labels(samples, segmentation_labels, spacing, origin)
    return bool(np.all((values <= 0) | (values == label)))


def build_graph_from_points(points, spacing, connectivity=26, *, segmentation_labels=None, origin=(0, 0, 0),
                            separated_label_values=(), blocked_label_pairs=(), triangle_records=None, review_stages=None):
    """Connect voxel-center skeleton points by face (6) or face/edge/corner (26)."""
    connectivity = validate_graph_connectivity(connectivity)
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    spacing = np.asarray(spacing, dtype=float).reshape(3)
    if len(points) == 0:
        graph = GraphData()
        if review_stages is not None:
            review_stages["Voxel graph"] = graph
        return graph
    scaled = points / spacing
    tree = cKDTree(scaled)
    pairs = tree.query_pairs(r=(1. if connectivity == 6 else np.sqrt(3)) * (1.0 + 1e-11), output_type="ndarray")
    if connectivity == 6 and len(pairs):
        delta = np.abs(scaled[pairs[:, 0]] - scaled[pairs[:, 1]])
        pairs = pairs[(np.count_nonzero(delta > 1e-7, axis=1) == 1)
                      & np.isclose(np.max(delta, axis=1), 1., rtol=0, atol=1e-7)]
    edges = np.asarray(pairs, dtype=int).reshape(-1, 2) if len(pairs) > 0 else np.empty((0, 2), dtype=int)
    separated = {int(value) for value in separated_label_values if int(value) > 0}
    blocked = {frozenset(map(int, pair)) for pair in blocked_label_pairs}
    if segmentation_labels is not None and (len(separated) > 1 or blocked) and len(edges):
        # Separate skeleton passes must not acquire direct branch-to-branch
        # contacts when the merged point set is searched for voxel neighbors.
        # Trunk interfaces are retained: only two distinct configured branch
        # labels on the same candidate edge make it ineligible.
        keep = []
        for left, right in edges:
            ends = points[[left, right]]
            count = max(3, int(np.ceil(np.max(np.abs((ends[1] - ends[0]) / spacing)) * 4)) + 1)
            samples = ends[0] + np.linspace(0., 1., count)[:, None] * (ends[1] - ends[0])
            values = set(_sample_graph_labels(samples, segmentation_labels, spacing, origin))
            keep.append(len(values & separated) < 2 and not any(pair <= values for pair in blocked))
        edges = edges[np.asarray(keep, dtype=bool)]
    graph = GraphData(points=points, edges=edges)
    if review_stages is not None:
        review_stages["Voxel graph"] = graph
    kwargs = {"records": triangle_records} if triangle_records is not None else {}
    graph = remove_triangle_cycles(graph, segmentation_labels=segmentation_labels, spacing=spacing, origin=origin, **kwargs)
    return graph


def remove_triangle_cycles(graph, *, segmentation_labels=None, spacing=(1, 1, 1), origin=(0, 0, 0), records=None):
    """Contract isolated triangle junctions to their physical-coordinate centroid.

    Keep external edges by remapping their endpoints, without another spatial
    neighbor search. Overlapping triangles, closed triangular rings and patches
    whose contraction would merge distinct external edges are left unchanged.
    Contraction depends only on geometry and topology, regardless of source
    labels. Label, spacing and origin keywords remain accepted for compatibility.
    The historical function name is retained for existing callers.
    """
    if len(graph.edges) == 0:
        return graph
    G = graph_to_networkx(graph)
    triangles = []
    membership = np.zeros(len(graph.points), dtype=int)
    for left in G:
        for middle in G[left]:
            if middle <= left:
                continue
            for right in G[left].keys() & G[middle].keys():
                if right > middle:
                    triangle = (left, middle, right)
                    triangles.append(triangle)
                    membership[list(triangle)] += 1

    junctions = []
    for triangle in sorted(triangles):
        if np.any(membership[list(triangle)] != 1):
            continue
        external = set().union(*(G[node] for node in triangle)) - set(triangle)
        if len(external) >= 3:
            junctions.append(triangle)
    if not junctions:
        return graph

    representative = np.arange(len(graph.points))
    for triangle in junctions:
        representative[list(triangle)] = triangle[0]
    edges = np.asarray(list(G.edges()), dtype=int).reshape(-1, 2)
    mapped = np.sort(representative[edges], axis=1)
    external_edges = mapped[mapped[:, 0] != mapped[:, 1]]
    unique_edges, counts = np.unique(external_edges, axis=0, return_counts=True)
    # GraphData has no parallel-edge identity. Keep both patches intact if
    # contraction would collapse separate external connections into one edge.
    unsafe = set(unique_edges[counts > 1].ravel())
    junctions = [triangle for triangle in junctions if triangle[0] not in unsafe]
    if not junctions:
        return graph

    points = np.asarray(graph.points, dtype=float).copy()
    keep = np.ones(len(points), dtype=bool)
    representative = np.arange(len(points))
    for triangle in junctions:
        if records is not None:
            ring = list(triangle) + [triangle[0]]
            records.append({"decision": "contracted", "reason": "isolated triangle to centroid",
                            "points_mm": points[ring].tolist()})
        points[triangle[0]] = np.mean(points[list(triangle)], axis=0)
        representative[list(triangle)] = triangle[0]
        keep[list(triangle[1:])] = False
    compact_index = np.cumsum(keep) - 1
    new_edges = np.sort(compact_index[representative[edges]], axis=1)
    # Only the triangle's internal edges become self-edges under this mapping.
    new_edges = new_edges[new_edges[:, 0] != new_edges[:, 1]]
    return GraphData(points=points[keep], edges=np.unique(new_edges, axis=0))


def remove_terminal_rings(graph):
    """Remove closed chains attached at one junction, preserving all outside arms."""
    from collections import defaultdict
    from .hierarchy import graph_edge_chains

    network = graph_to_networkx(graph)
    by_anchor = defaultdict(list)
    for chain in graph_edge_chains(graph):
        if len(chain) > 3 and chain[0] == chain[-1] and network.degree(chain[0]) > 2:
            by_anchor[chain[0]].append(chain)
    # Remove loops together only when a genuine outside arm remains at the
    # attachment. An isolated figure-eight has no stem and is retained.
    rings = [(chain, network.degree(anchor) - 2 * len(chains))
             for anchor, chains in by_anchor.items()
             if network.degree(anchor) > 2 * len(chains)
             for chain in chains]
    if not rings:
        return graph, []
    keep = np.ones(len(graph.points), dtype=bool)
    records = []
    for chain, external_count in rings:
        keep[chain[1:-1]] = False
        records.append(dict(points_mm=graph.points[chain].tolist(), input_node_indices=list(map(int, chain)),
                            decision="removed", reason="single_attachment_terminal_ring", external_edges=external_count))
    keep_edges = keep[graph.edges].all(axis=1)
    remap = np.cumsum(keep) - 1
    return GraphData(points=graph.points[keep], edges=remap[graph.edges[keep_edges]]), records


def remove_short_terminal_branches(graph, min_edge_points=9, *, min_edge_count=None, records=None):
    """Remove short terminal branches from a skeleton graph.

    The graph built from voxel skeleton points contains one graph edge per
    pair of neighbouring skeleton points.  This helper therefore measures a
    terminal branch by the number of consecutive graph edges from a degree-1
    endpoint to the next junction (or to the other endpoint of a simple
    component). The default removes arms with up to eight edges and retains
    nine-edge arms. Junction-to-junction links are preserved. ``min_edge_count``
    is accepted as a descriptive alias for callers that use edge terminology.

    After removal, retained nodes are compacted and reindexed.  The original
    skeleton mask and points remain available separately for visualization.
    """
    if min_edge_count is not None:
        min_edge_points = min_edge_count
    try:
        threshold = int(min_edge_points)
    except (TypeError, ValueError):
        threshold = 9
    threshold = max(0, threshold)
    if threshold <= 1 or len(getattr(graph, "edges", [])) == 0:
        return graph

    G = graph_to_networkx(graph)
    if G.number_of_edges() == 0:
        return graph

    degree = dict(G.degree())
    endpoints = sorted(int(node) for node, value in degree.items() if int(value) == 1)
    visited_edges = set()
    edges_to_remove = set()

    for start in endpoints:
        for neighbor in sorted(G.neighbors(start)):
            first_edge = tuple(sorted((int(start), int(neighbor))))
            if first_edge in visited_edges:
                continue
            path_edges = []
            path_nodes = [int(start), int(neighbor)] if records is not None else None
            previous = int(start)
            current = int(neighbor)
            visited_edges.add(first_edge)
            path_edges.append(first_edge)

            # Walk until the next endpoint, a junction, or a malformed graph
            # boundary.  Degree-2 nodes are the interior of one logical arm.
            while int(degree.get(current, 0)) == 2:
                neighbors = sorted(int(value) for value in G.neighbors(current))
                next_nodes = [value for value in neighbors if value != previous]
                if not next_nodes:
                    break
                nxt = int(next_nodes[0])
                edge = tuple(sorted((current, nxt)))
                if edge in visited_edges:
                    break
                path_edges.append(edge)
                if path_nodes is not None:
                    path_nodes.append(nxt)
                visited_edges.add(edge)
                previous, current = current, nxt

            if len(path_edges) < threshold:
                edges_to_remove.update(path_edges)
                if records is not None:
                    records.append({"decision": "removed", "reason": f"{len(path_edges)} edges, minimum {threshold}",
                                    "points_mm": np.asarray(graph.points)[path_nodes].tolist()})

    if not edges_to_remove:
        return graph
    retained_edges = [
        (int(edge[0]), int(edge[1]))
        for edge in np.asarray(graph.edges, dtype=int).reshape(-1, 2)
        if tuple(sorted((int(edge[0]), int(edge[1])))) not in edges_to_remove
    ]
    if not retained_edges:
        return GraphData()
    used_nodes = sorted({node for edge in retained_edges for node in edge})
    node_map = {old: new for new, old in enumerate(used_nodes)}
    new_edges = np.asarray(
        [[node_map[int(left)], node_map[int(right)]] for left, right in retained_edges],
        dtype=int,
    ).reshape(-1, 2)
    new_points = np.asarray(graph.points, dtype=float)[np.asarray(used_nodes, dtype=int)]
    return GraphData(points=new_points, edges=new_edges)


def graph_to_networkx(graph):
    G = nx.Graph()
    for i in range(len(graph.points)):
        G.add_node(i)
    for e in np.asarray(graph.edges, dtype=int):
        if len(e) == 2:
            G.add_edge(int(e[0]), int(e[1]))
    return G


def graph_to_polydata(points, edges):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    poly = pv.PolyData(points)
    if len(edges) == 0:
        return poly
    cells = np.empty((len(edges), 3), dtype=np.int64)
    cells[:, 0] = 2
    cells[:, 1] = edges[:, 0]
    cells[:, 2] = edges[:, 1]
    poly.lines = cells.ravel()
    return poly
