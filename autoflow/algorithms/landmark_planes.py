"""Place planes on explicit labeled arms of the physical path multigraph.

Landmark failures are omissions unless an explicit portal flow-end fallback is configured.
Fallback selections retain their requested anchor and omission reason in provenance.
"""

from itertools import product

import networkx as nx
import numpy as np

from ..plane_rules import placement_count
from .planes import _build_plane, _sample_path_labels
from .placement_warnings import placement_warning_codes


PATTERNS = {
    "pulmonary_split": ("MPA", "LPA", "RPA"),
    "portal_confluence": ("SMV", "SV", "PV"),
    "vertebral_confluence": ("LVA", "RVA", "BA"),
    "pca_split": ("BA", "LPCA", "RPCA"),
    "left_carotid_split": ("LICA", "LMCA", "ACA"),
    "right_carotid_split": ("RICA", "RMCA", "ACA"),
    "sinus_confluence": ("SSS", "StrS", "LTS", "RTS"),
}


class ConnectionGraph:
    def __init__(self, paths, candidates, infos, label_map, *, segmentation_labels=None,
                 spacing=(1, 1, 1), origin=(0, 0, 0), radius_contexts=None):
        self.paths, self.infos, self.labels = paths, list(infos or []), dict(label_map or {})
        self.graph, self.edges, self.spans = nx.MultiGraph(), {}, {}
        self.cums = [np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] for p in paths]
        for label, rows in candidates.items():
            for row in rows:
                self.spans.setdefault((row["path_index"], int(label)), []).append(row)
        for index, points in enumerate(paths):
            if len(points) < 2:
                continue
            info = self.infos[index] if index < len(self.infos) else {}
            group = str(info.get("group_name", ""))
            endpoints = []
            for side, point in (("start", points[0]), ("end", points[-1])):
                node = int(info.get(side + "_node", -1))
                endpoints.append((group, "node", node) if node >= 0 else (group, "point", *np.round(point, 6)))
            u, v = endpoints
            self.edges[index] = (u, v)
            self.graph.add_edge(u, v, key=index, path_index=index, weight=float(self.cums[index][-1]))
        self.components = {}
        for component, nodes in enumerate(nx.connected_components(self.graph)):
            for node in nodes:
                self.components[node] = component
        self.cache = {}
        self.trunk_spacing = np.asarray(spacing, dtype=float)
        self.trunk_radius_contexts = radius_contexts
        self.trunk_segmentation = segmentation_labels
        self.trunk_origin = origin
        self._trunk_radius_context = None

    def trunk_radii(self, index, points):
        context = (self.trunk_radius_contexts[index] if self.trunk_radius_contexts is not None
                   and index < len(self.trunk_radius_contexts) else None)
        if context is None and self.trunk_segmentation is not None:
            if self._trunk_radius_context is None:
                from .path_smoothing import PathSmoothingContext
                self._trunk_radius_context = PathSmoothingContext(np.asarray(self.trunk_segmentation)>0,
                    self.trunk_spacing, self.trunk_origin)
            context = self._trunk_radius_context
        return np.ones(len(points)) if context is None else context.radii(points)

    def observed_connections(self):
        """All actual cross-label arms; labels are never anatomy templates."""
        if "observed_connections" not in self.cache:
            from .label_connections import build_observed_connections
            candidates = {}
            for (index, value), spans in self.spans.items():
                candidates.setdefault(value, []).extend(spans)
            self.cache["observed_connections"] = build_observed_connections(self.paths, candidates, self.infos)
        return self.cache["observed_connections"]

    def choice_component(self, choice):
        return self.components[self.edges[choice["chain"][0]["path_index"]][0]]

    def interval_choices(self, name, spec):
        """Choose own-label intervals, independently in physical components."""
        value = int(self.labels.get(name, int(name) if str(name).isdigit() else 0))
        by_component = {}
        for (index, label), spans in self.spans.items():
            if label != value or index not in self.edges:
                continue
            component = self.components[self.edges[index][0]]
            if spec.get("_components") is not None and component not in spec["_components"]:
                continue
            component = -1 if spec.get("scope") == "label" else component
            hierarchy = self.infos[index].get("hierarchy", {}) if index < len(self.infos) else {}
            for span in spans:
                by_component.setdefault(component, []).append((span, hierarchy))
        selections, omissions = [], []
        for component, rows in sorted(by_component.items()):
            level = None if spec["anchor"] == "label_longest" else spec.get("level", 1) - 1
            if spec["anchor"] == "label_terminal":
                levels = [hierarchy.get("label_local_levels", {}).get(str(value)) for _, hierarchy in rows]
                levels = [item for item in levels if item is not None]
                if not levels:
                    omissions.append("label_level_unavailable")
                    continue
                level = max(levels)
            neighbours = set()
            condition_satisfied = None
            required = set()
            if spec.get("when_connected_to"):
                for event in self.observed_connections()[0]:
                    for span, _ in event["selected"].get(value, []):
                        if component == -1 or self.components[self.edges[span["path_index"]][0]] == component:
                            neighbours.update(event["labels"])
                required = {int(self.labels.get(token, int(token) if token.isdigit() else 0))
                            for token in spec["when_connected_to"]}
                condition_satisfied = required <= neighbours
                if not condition_satisfied:
                    level = spec["otherwise_level"] - 1
            eligible = [(span, hierarchy) for span, hierarchy in rows if level is None or
                        hierarchy.get("label_local_levels", {}).get(str(value)) == level]
            if not eligible:
                omissions.append("label_level_unavailable")
                continue
            eligible.sort(key=lambda row: (-round(row[0]["length_mm"], 6), row[0]["path_index"], row[0]["segment_index"]))
            policy = "longest" if level is None else spec.get("path_selection", "unique")
            ambiguous = (policy == "unique" and len(eligible) > 1) or (
                policy == "longest" and len(eligible) > 1 and
                abs(eligible[0][0]["length_mm"] - eligible[1][0]["length_mm"]) < 1e-6)
            if ambiguous:
                omissions.append("ambiguous_label_level" if level is not None else "ambiguous_label_interval")
                continue
            for span, hierarchy in (eligible if policy == "all" else eligible[:1]):
                selections.append({"chain": [{"path_index": span["path_index"], "span": span,
                                               "reverse": hierarchy.get("flow_sign") == -1}],
                                   "anchor_nodes": [], "boundary_path_indices": [], "path_selection": policy,
                                   "route_path_indices": [span["path_index"]],
                                   "paths_at_level": sorted({row[0]["path_index"] for row in eligible}),
                                   "label_level": None if level is None else level + 1,
                                   "component_index": component, "selection_scope":spec.get("scope","component"),
                                   "connected_labels": sorted(neighbours),
                                   "conditional_level": bool(spec.get("when_connected_to")),
                                   "conditional_level_fallback": condition_satisfied is False,
                                   "requested_label_level": spec.get("level"),
                                   "missing_connected_labels": sorted(required - neighbours)})
        return selections, (omissions[0] if omissions else "" if selections else "no_label_path")

    def connection_choices(self, name, spec):
        value = int(self.labels.get(name, int(name) if str(name).isdigit() else 0))
        selections = []
        for event in self.observed_connections()[0]:
            for span, reverse in event["selected"].get(value, []):
                selections.append({"chain": [{"path_index": span["path_index"], "span": span, "reverse": reverse}],
                    "anchor_nodes": [{"group_name": event["group_name"], "node_id": event["node_id"],
                                      "point_mm": event["point_mm"]}],
                    "boundary_path_indices": sorted({row["path_index"] for row in event["boundary_ports"]}),
                    "connection_id": event["event_id"], "connection_kind": event["kind"],
                    "connected_labels": event["labels"], "connection_side": bool(reverse)})
        return selections, "" if selections else "label_connection_not_found"

    def boundary(self, nodes):
        nodes = set(nodes)
        result = []
        for index, (u, v) in self.edges.items():
            if (u in nodes) != (v in nodes):
                result.append((index, u if u in nodes else v))
        return result

    def intervals(self, index, name):
        return self.spans.get((index, int(self.labels.get(name, 0))), [])

    def arm(self, index, node, name):
        rows = self.intervals(index, name)
        if not rows:
            return None
        start = self.edges[index][0] == node
        length = self.cums[index][-1]
        distance = lambda row: row["start_distance_mm"] if start else length - row["end_distance_mm"]
        row = min(rows, key=distance)
        return {"path_index": index, "node": node, "span": row,
                "reverse": not start, "distance_to_label_mm": float(distance(row))}

    @staticmethod
    def node_record(node):
        return {"group_name": node[0], "node_id": int(node[2]) if node[1] == "node" else None,
                "point_mm": list(node[2:]) if node[1] == "point" else None}

    def match(self, anchor, target):
        key = (anchor, target if anchor == "aortic_origin" else "")
        if key in self.cache:
            return self.cache[key]
        names = PATTERNS.get(anchor)
        roles = {name: (name,) for name in names or ()}
        if anchor == "aortic_origin":
            roles = {target: (target,), "aorta_1": ("AAO", "ARCH", "DAO"),
                     "aorta_2": ("AAO", "ARCH", "DAO")}
        if not roles:
            return [], "unknown_landmark"
        junctions = {node for node in self.graph if self.graph.degree(node) >= 3}
        regions = [(node,) for node in junctions]
        # An anatomical confluence can occupy two neighboring physical forks.
        # Only an internal path containing related labels may extend a region.
        related = {name for options in roles.values() for name in options}
        for index, (u, v) in self.edges.items():
            if u != v and u in junctions and v in junctions and any(self.intervals(index, name) for name in related):
                regions.append((u, v))
        matches = []
        for region in regions:
            boundary = self.boundary(region)
            if len(boundary) < len(roles):
                continue
            options = []
            for role, labels in roles.items():
                arms = []
                for index, node in boundary:
                    rows = [self.arm(index, node, name) for name in labels]
                    rows = [row for row in rows if row is not None]
                    if rows:
                        arms.append(min(rows, key=lambda row: row["distance_to_label_mm"]))
                options.append(arms)
            if any(not choices for choices in options):
                continue
            assignments = {}
            for combination in product(*options):
                indices = [arm["path_index"] for arm in combination]
                if len(set(indices)) != len(indices):
                    continue
                # The two unnamed aorta arms are interchangeable.
                signature = tuple(sorted(indices[-2:])) if anchor == "aortic_origin" else ()
                signature = ((indices[0],) + signature) if anchor == "aortic_origin" else tuple(indices)
                cost = sum(arm["distance_to_label_mm"] for arm in combination)
                assignments.setdefault(signature, (cost, dict(zip(roles, combination))))
            if not assignments:
                continue
            best = sorted(assignments.values(), key=lambda row: row[0])
            ambiguous = len(best) > 1 and abs(best[0][0] - best[1][0]) < 1e-6
            internal = sum(self.cums[i][-1] for i, (u, v) in self.edges.items() if u in region and v in region)
            matches.append({"nodes": region, "arms": best[0][1], "boundary": boundary,
                            "score": (len(region), float(internal), best[0][0]), "ambiguous": ambiguous,
                            "component": self.components[region[0]]})
        # Pick at most one anatomical landmark per physical connected component.
        # Equally supported alternatives are reported, never broken by path ID.
        selected, ambiguous = [], False
        for component in sorted({row["component"] for row in matches}):
            rows = sorted((row for row in matches if row["component"] == component), key=lambda row: row["score"])
            best = rows[0]
            tied = len(rows) > 1 and np.allclose(best["score"], rows[1]["score"], rtol=0, atol=1e-6)
            if best["ambiguous"] or tied:
                ambiguous = True
            else:
                selected.append(best)
        result = selected, ("ambiguous_landmark" if ambiguous else "landmark_not_found" if not selected else "")
        self.cache[key] = result
        return result

    def portal_route(self):
        if "portal_route" in self.cache:
            return self.cache["portal_route"]
        matches, reason = self.match("portal_confluence", "PV")
        routes = []
        for match in matches:
            arm = match["arms"]["PV"]
            chain, seen = [], set(match["nodes"])
            while arm is not None:
                index, node = arm["path_index"], arm["node"]
                if len(self.intervals(index, "PV")) != 1:
                    reason = "portal_interval_not_contiguous"
                    break
                if index in {row["path_index"] for row in chain}:
                    reason = "portal_route_cycle"
                    break
                chain.append(arm)
                u, v = self.edges[index]
                far = v if node == u else u
                if far in seen:
                    reason = "portal_route_cycle"
                    break
                seen.add(far)
                next_arms = [self.arm(i, far, "PV") for i, n in self.boundary((far,)) if i != index]
                next_arms = [row for row in next_arms if row is not None]
                if len(next_arms) >= 2:
                    terminal = self.arm(index, far, "PV")
                    routes.append({"match": match, "chain": chain, "terminal": terminal,
                                   "split_node": far})
                    break
                if len(next_arms) != 1 or self.graph.degree(far) != 2:
                    reason = "pv_first_split_not_found"
                    break
                arm = next_arms[0]
        result = routes, reason if not routes else ""
        self.cache["portal_route"] = result
        return result

    def resolve(self, name, spec, *, is_supported=None):
        anchor = spec["anchor"]
        from .label_branches import BRANCH_ANCHORS, LabelBranches
        if anchor == "straight_label_trunk":
            from .straight_trunk import straight_trunk
            if 'label_branches' not in self.cache:
                self.cache['label_branches'] = LabelBranches(self)
            return straight_trunk(self.cache['label_branches'], name, spec)
        if anchor in BRANCH_ANCHORS:
            if 'label_branches' not in self.cache:
                self.cache['label_branches'] = LabelBranches(self)
            if anchor == "continuous_pca_inlet":
                return self.cache['label_branches'].resolve(name, spec, is_supported=is_supported)
            return self.cache['label_branches'].resolve(name, spec)
        if anchor in {"label_trunk", "label_reference"}:
            from .label_trunks import LabelTrunks
            if 'continuous_trunks' not in self.cache:
                self.cache['continuous_trunks'] = LabelTrunks(self)
            return self.cache['continuous_trunks'].resolve(name, spec)
        if anchor == "label_connections":
            return self.connection_choices(name, spec)
        if anchor == "label_longest" or (anchor in {"label_level","label_terminal"} and
                (spec.get("path_selection") == "longest" or spec.get("when_connected_to") or spec.get("scope")=="label")):
            return self.interval_choices(name, spec)
        if anchor in {"label_level", "label_terminal"}:
            by_component = {}
            for index, (u, v) in self.edges.items():
                if not self.intervals(index, name):
                    continue
                hierarchy = self.infos[index].get("hierarchy", {}) if index < len(self.infos) else {}
                level = hierarchy.get("label_local_levels", {}).get(str(self.labels.get(name, 0)))
                if level is not None:
                    by_component.setdefault(self.components[u], []).append((index, level, hierarchy))
            choices, ambiguous = [], False
            for rows in by_component.values():
                level = max(row[1] for row in rows) if anchor == "label_terminal" else spec.get("level", 1) - 1
                eligible = [row for row in rows if row[1] == level]
                policy = spec.get("path_selection", "unique")
                if policy == "longest" and eligible:
                    def length(row):
                        return max((span["length_mm"] for span in self.intervals(row[0], name)), default=0.)
                    eligible.sort(key=length, reverse=True)
                    if len(eligible) > 1 and abs(length(eligible[0]) - length(eligible[1])) < 1e-6:
                        ambiguous = True
                        continue
                    eligible = eligible[:1]
                elif policy == "unique" and len(eligible) != 1:
                    ambiguous |= len(eligible) > 1
                    continue
                for index, _, hierarchy in eligible:
                    spans = self.intervals(index, name)
                    if len(spans) != 1:
                        ambiguous = True
                        continue
                    reverse = hierarchy.get("flow_sign") == -1
                    choices.append({"chain": [{"path_index": index, "span": spans[0], "reverse": reverse}],
                                    "anchor_nodes": [], "boundary_path_indices": [], "label_level": int(level) + 1,
                                    "path_selection": policy,
                                    "paths_at_level": sorted(row[0] for row in rows if row[1] == level)})
            return choices, "ambiguous_label_level" if ambiguous else "label_level_unavailable" if not choices else ""
        if anchor in {"pv_first_split", "portal_trunk"}:
            routes, reason = self.portal_route()
            return [{"chain": [row["terminal"]] if anchor == "pv_first_split" else row["chain"],
                     "anchor_nodes": [self.node_record(row["split_node"])] if anchor == "pv_first_split" else
                         [self.node_record(node) for node in row["match"]["nodes"]],
                     "boundary_path_indices": [i for i, n in self.boundary((row["split_node"],))],
                     "route_path_indices": [arm["path_index"] for arm in row["chain"]]} for row in routes], reason
        if anchor == "arch_route":
            return self.arch_route(name)
        matches, reason = self.match(anchor, name)
        choices = []
        for match in matches:
            arm = match["arms"].get(name)
            if arm is None:
                continue
            choices.append({"chain": [arm], "anchor_nodes": [self.node_record(node) for node in match["nodes"]],
                            "boundary_path_indices": sorted(i for i, n in match["boundary"]),
                            "matched_arms": {key: value["path_index"] for key, value in match["arms"].items()}})
        return choices, reason or ("target_label_not_on_landmark" if not choices else "")

    def arch_route(self, name):
        # Annotation transitions may lie inside a raw edge. Keep the full edge
        # multigraph and find a unique simple route between AAO and DAO spans.
        active = {i for i in self.edges if any(self.intervals(i, label) for label in ("AAO", "ARCH", "DAO"))}
        starts = [i for i in active if self.intervals(i, "AAO")]
        ends = [i for i in active if self.intervals(i, "DAO")]
        routes = {}
        adjacency = {}
        for index in active:
            for node in self.edges[index]:
                adjacency.setdefault(node, []).append(index)
        def walk(index, chain, visited_nodes):
            if len(routes) > 1:
                return
            if index in ends:
                if any(self.intervals(i, name) for i in chain):
                    routes[tuple(chain)] = chain
                return
            for node in self.edges[index]:
                if node in visited_nodes:
                    continue
                for other in adjacency[node]:
                    if other not in chain:
                        walk(other, chain + [other], visited_nodes | {node})
        for index in starts:
            walk(index, [index], set())
        if len(routes) != 1:
            return [], "ambiguous_arch_route" if routes else "arch_route_not_found"
        chain = next(iter(routes.values()))
        arms = []
        for position, index in enumerate(chain):
            spans = self.intervals(index, name)
            if not spans:
                continue
            if len(spans) != 1:
                return [], "ambiguous_arch_interval"
            if position + 1 < len(chain):
                far = next(iter(set(self.edges[index]) & set(self.edges[chain[position + 1]])))
                reverse = self.edges[index][0] == far
            elif position:
                near = next(iter(set(self.edges[index]) & set(self.edges[chain[position - 1]])))
                reverse = self.edges[index][1] == near
            else:
                reverse = False
            arms.append({"path_index": index, "span": spans[0], "reverse": reverse})
        return [{"chain": arms, "anchor_nodes": [], "boundary_path_indices": [], "route_path_indices": chain}], ""


def _landmark_route_spans(selection, smooth_paths):
    spans = []
    for arm in selection["chain"]:
        index, source = arm["path_index"], arm["span"]
        smooth = smooth_paths[index]
        cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
        lo, hi = source["sample_start"], source["sample_end"]
        if hi >= len(smooth) or hi <= lo:
            continue
        start, end = float(cum[lo]), float(cum[hi])
        if "entry_neighbour" in arm:
            adjacent = cum[arm["entry_neighbour"]]
            if arm["reverse"]:
                end = (end + adjacent) / 2
            else:
                start = (start + adjacent) / 2
        if "exit_neighbour" in arm:
            adjacent = cum[arm["exit_neighbour"]]
            if arm["reverse"]:
                start = (start + adjacent) / 2
            else:
                end = (end + adjacent) / 2
        spans.append(dict(arm, cumulative=cum, start=start, end=end, length=end - start))
    return spans


def _landmark_target(spans, nominal):
    local = nominal
    for arm in spans:
        if local <= arm["length"] + 1e-8:
            return arm, local
        local -= arm["length"]
    return spans[-1], local


def _landmark_plane_at_target(smooth_paths, arm, target, value, labels, spacing, origin,
                              mask4d, branch_labels, filter_defaults, rule, support_cache, flow_sign):
    index = arm["path_index"]
    plane = _build_plane(smooth_paths[index], arm["cumulative"], target, index)
    sampled_label = int(_sample_path_labels(np.asarray([plane.center]), labels, spacing, origin)[0])
    if sampled_label != value:
        return plane, "center_outside_label", dict(sampled_label=sampled_label), None
    plane.segmentation_label = value
    if flow_sign == -1:
        plane.normal = -plane.normal
    if mask4d is None:
        return plane, "", {}, None
    from .metrics.sampling import filter_planes_by_branch_support

    enabled = rule.get("fov_boundary_filter")
    enabled = filter_defaults.get("fov_boundary_filter", True) if enabled is None else enabled
    fraction = rule.get("fov_boundary_max_fraction")
    fraction = filter_defaults.get("fov_boundary_max_fraction", .25) if fraction is None else fraction
    check = rule.get("segmentation_filter")
    check = filter_defaults.get("segmentation_filter", True) if check is None else check
    kept, reports = filter_planes_by_branch_support([plane], mask4d, spacing, origin,
        branch_labels_3d=branch_labels, segmentation_labels_3d=labels,
        support_cache=support_cache, check_branch_support=check,
        fov_boundary_max_fraction=fraction if enabled else None,
        voxel_centered=bool(filter_defaults.get("voxel_centered", False)))
    report = reports[0]
    if not kept or (check and report.get("max_cell_count", 1) == 0):
        evidence = {key: report[key] for key in (
            "supported_phase_count", "phase_count", "max_cell_count", "fov_boundary") if key in report}
        return plane, report.get("reason") or "no_label_section", evidence, None
    return plane, "", {}, report.get("fov_boundary")


def _local_pca_supported(selection, spec, smooth_paths, plane_at_target):
    spans = _landmark_route_spans(selection, smooth_paths)
    length = sum(arm["length"] for arm in spans)
    if length <= 1e-8:
        return False
    for fraction in spec["fractions"]:
        arm, local = _landmark_target(spans, length * fraction)
        target = arm["end"] - local if arm["reverse"] else arm["start"] + local
        _, reason, _, _ = plane_at_target(arm, target)
        if reason:
            return False
    return True


def _placement_trace(selection, requested, spec, condition, spans, arm, smooth_paths, nominal, target, total, short):
    """Record the exact path, measuring endpoint and resulting arc position."""
    from_end = spec["position"] == "before_end" or spec.get("fraction_reference") == "flow_end"
    anchor_arm = spans[-1] if from_end else spans[0]
    from_path_end = bool(anchor_arm["reverse"]) != from_end
    anchor_arc = anchor_arm["end"] if from_path_end else anchor_arm["start"]
    path = anchor_arm["path_index"]
    point = [float(np.interp(anchor_arc, anchor_arm["cumulative"], smooth_paths[path][:, i]))
             for i in range(3)]
    by_flow = spec.get("fraction_reference") or spec["position"] == "after_start" or spec["anchor"] == "flow_inlet_branch"
    direction = "B" if from_end else "A" if by_flow else "C"
    distance = total - nominal if from_end else nominal
    return {
        "path_selection": {
            "policy": ("shortest_ba_route" if requested["anchor"] == "ba_pca_shortest_entry"
                       else selection.get("path_selection") or requested.get("path_selection", "unique")),
            "path_index": arm["path_index"], "label_interval_index": arm["span"]["segment_index"],
            "interval_path_arc_mm": [arm["start"], arm["end"]],
            "measurement_path_indices": [part["path_index"] for part in spans],
            "reference_path_indices": selection.get("branch_ba_route_path_indices", selection["boundary_path_indices"]),
            "selection_distance_mm": selection.get("branch_ba_distance_mm"),
            "selection_origin_mm": selection.get("branch_ba_root_point_mm"),
        },
        "start": {
            "requested_anchor": requested["anchor"], "effective_anchor": spec["anchor"],
            "connection": selection.get("connection_kind"), "reference_labels": selection.get("reference_labels", []),
            "path_index": path, "path_arc_mm": float(anchor_arc), "point_mm": point, "direction": direction,
            "condition": condition, "fallback_reason": selection.get("fallback_reason"),
        },
        "position": {
            "method": spec["position"], "interval_length_mm": float(total), "distance_mm": float(distance),
            "fraction": float(distance / total) if spec["position"] == "fractions" else None,
            "requested_offset_mm": (float(distance) if spec["position"] == "fixed_spacing" else
                                    float(spec.get("offset_mm", 5.)) if spec["position"] != "fractions" else None),
            "midpoint_for_short_interval": bool(short), "plane_path_arc_mm": float(target),
        },
    }


def generate_landmark_label_planes(context, name, value, rule, smooth_paths, segmentation_labels, spacing,
                                   qc, path_qc, *, origin=(0, 0, 0), mask4d=None, branch_labels=None, filter_defaults=None,
                                   support_cache=None):
    """Resolve each declarative position, recording all omissions and provenance."""
    output, seen = [], set()
    anchors = {spec["anchor"] for spec in rule["placements"]}
    from .label_branches import BRANCH_ANCHORS
    source = ("single_label_branches" if anchors <= BRANCH_ANCHORS else
              "continuous_label_trunks" if anchors <= {"label_trunk", "label_reference", "straight_label_trunk"} else
              "observed_label_connections" if "label_connections" in anchors else
              "label_path_properties" if anchors <= {"label_level", "label_longest", "label_terminal"}
              else "anatomical_landmarks")
    qc.update(status="selected", selection_source=source, selection_warnings=[], placement_warnings=[],
              main_path="landmark", selected_main_paths=[], main_path_count=0, placements=[])
    filter_defaults = dict(filter_defaults or {})
    support_cache = {} if support_cache is None else support_cache
    for placement_index, declared_spec in enumerate(rule["placements"]):
        spec = declared_spec
        random_range = None
        if spec["position"] == "random":
            random_range = list(spec.get("fraction_range", [0.1, 0.9]))
            # Resolve anatomical eligibility and competing branches before RNG.
            # Fixed probes keep selection independent of the realized position.
            spec = dict(spec, position="fractions", fractions=[.1, .5, .9])
        def plane_at_target(arm, target):
            index = arm["path_index"]
            info = context.infos[index] if index < len(context.infos) else {}
            flow_sign = info.get("hierarchy", {}).get("flow_sign")
            return _landmark_plane_at_target(smooth_paths, arm, target, value, segmentation_labels,
                spacing, origin, mask4d, branch_labels, filter_defaults, rule, support_cache, flow_sign)

        if spec["anchor"] == "continuous_pca_inlet":
            def is_supported(selection):
                return _local_pca_supported(selection, spec, smooth_paths, plane_at_target)

            selections, reason = context.resolve(name, spec, is_supported=is_supported)
        else:
            selections, reason = context.resolve(name, spec)
        count = placement_count(declared_spec)
        placement_qc = {"placement_index": placement_index, "spec": declared_spec, "status": "resolved" if selections else "omitted",
                        "reason": reason, "resolved_count": len(selections)}
        if spec["anchor"] in {"label_trunk","label_reference"}:
            placement_qc["trunk_selection"] = list(context.cache['continuous_trunks'].audit)
            if reason and selections:
                missing = sum(row.get('failed_components',0) for row in placement_qc['trunk_selection']) or 1
                qc["requested_plane_count"] += count*missing
                qc.setdefault("omitted_positions", []).append({"reason":reason,"placement_index":placement_index})
        if spec["anchor"] == "straight_label_trunk":
            placement_qc["trunk_selection"] = list(context.cache['label_branches'].audit)
        if spec["anchor"] in BRANCH_ANCHORS:
            placement_qc["branch_selection"] = list(context.cache['label_branches'].audit)
            if reason and selections:
                missing = sum(row.get('failed_origins',0) for row in placement_qc['branch_selection']) or 1
                qc["requested_plane_count"] += count*missing
                qc.setdefault("omitted_positions", []).append({"reason":reason,"placement_index":placement_index})
        qc["placements"].append(placement_qc)
        if not selections:
            qc["requested_plane_count"] += count
        if reason:
            qc["selection_warnings"].append(reason)
        if not selections:
            qc.setdefault("omitted_positions", []).append({"reason": reason, "placement_index": placement_index,
                "anchor": spec["anchor"], "requested_plane_count": count})
            continue
        requested_spec = spec
        for selection in selections:
            if selection.get("connection_fallback"):
                qc["placement_warnings"].append("connection_anchor_fallback")
            if selection.get("conditional_level_fallback"):
                qc["placement_warnings"].append("conditional_level_fallback")
            spec = selection.get("placement_spec", requested_spec)
            if random_range is not None:
                sampled_fraction = float(np.random.default_rng().uniform(*random_range))
                placement_qc.setdefault("sampled_fractions", []).append(sampled_fraction)
                placement_qc["sampled_fraction"] = sampled_fraction
                spec = dict(spec, position="fractions", fractions=[sampled_fraction])
                if selection.get("fallback_endpoint") == "flow_end":
                    spec["fraction_reference"] = "flow_end"
            count = placement_count(spec)
            qc["requested_plane_count"] += count
            spans = _landmark_route_spans(selection, smooth_paths)
            total = sum(arm["length"] for arm in spans)
            if not spans or total <= 1e-8:
                qc.setdefault("omitted_positions", []).append({"reason": "empty_landmark_interval", "placement_index": placement_index})
                continue
            requires_flow = spec["position"] in {"before_end", "after_start"} or spec.get("fraction_reference")
            flow_unavailable = requires_flow and any(
                arm["path_index"] >= len(context.infos) or
                context.infos[arm["path_index"]].get("hierarchy", {}).get("flow_sign") not in (-1, 1)
                for arm in spans
            )
            flow_midpoint = flow_unavailable and spec.get("flow_direction_fallback") == "midpoint"
            if flow_unavailable and not flow_midpoint:
                qc.setdefault("omitted_positions", []).append({"reason":"flow_direction_unavailable",
                    "placement_index":placement_index,"anchor":spec["anchor"]})
                continue
            offset = float(spec.get("offset_mm", 5.))
            short = spec["position"] in {"near", "before_end", "after_start"} and offset > total
            if flow_midpoint or short:
                distances = [total / 2]
            elif spec["position"] == "fixed_spacing":
                distances = (spec["spacing_mm"] * (index + 1) for index in range(count))
            elif spec["position"] == "fractions":
                distances = [total * (1 - fraction if spec.get("fraction_reference") == "flow_end" else fraction)
                             for fraction in spec["fractions"]]
            else:
                distances = [total - offset if spec["position"] == "before_end" else offset]
            for nominal in distances:
                if nominal > total + 1e-8:
                    qc.setdefault("omitted_positions", []).append({
                        "reason": "fixed_spacing_outside_interval", "placement_index": placement_index,
                        "anchor": spec["anchor"], "requested_offset_mm": float(nominal),
                        "interval_length_mm": float(total)})
                    continue
                # Validate the declared position without moving it to a substitute.
                arm, local = _landmark_target(spans, nominal)
                index = arm["path_index"]
                arm["span"].update(selected_main_path=True, selection_reason=spec["anchor"])
                main_index = len(qc["selected_main_paths"])
                record = dict(arm["span"], main_path_index=main_index, requested_plane_count=1, actual_plane_count=0,
                              selection_reason=spec["anchor"])
                qc["selected_main_paths"].append(record)
                path_qc[index]["requested_plane_count"] += 1
                path_qc[index]["label_rules"].append({"label_name": name, "segmentation_label": value,
                    "main_path_index": main_index, "placement_index": placement_index, "anchor": spec["anchor"]})
                step = .5 * float(np.min(spacing))
                target = arm["end"] - local if arm["reverse"] else arm["start"] + local
                trace = _placement_trace(selection, requested_spec, spec, qc.get("label_presence_condition"),
                                         spans, arm, smooth_paths, nominal, target, total, short)
                if flow_midpoint:
                    trace["start"].update(direction="C", fallback_reason="flow_direction_unavailable")
                    trace["position"]["midpoint_for_uncertain_flow"] = True
                trials = [local]
                accepted, failure, support_evidence = None, "center_outside_label", {}
                for distance in trials:
                    plane, failure, support_evidence, fov = plane_at_target(arm, target)
                    if failure:
                        continue
                    hierarchy = context.infos[index].get("hierarchy", {}) if index < len(context.infos) else {}
                    signature = (index, round(float(target), 6))
                    duplicate = signature in seen
                    if requested_spec["anchor"] == "label_connections":
                        duplicate = any(old_index == index and abs(old_distance - target) < step
                                        for old_index, old_distance in seen)
                    if duplicate:
                        failure = "duplicate_landmark_position"
                        break
                    seen.add(signature)
                    plane.placement = {"schema": "autoflow.landmark_placement.v1", "anchor": spec["anchor"],
                        "placement_index": placement_index, "position": spec["position"], "rule_trace": trace,
                        "anchor_nodes": selection["anchor_nodes"], "boundary_path_indices": selection["boundary_path_indices"],
                        "matched_arms": selection.get("matched_arms", {}), "route_path_indices": selection.get("route_path_indices", []),
                        "label_interval_mm": [float(arm["start"]), float(arm["end"])],
                        "nominal_distance_in_interval_mm": float(local), "distance_in_interval_mm": float(distance),
                        "search_shift_mm": float(distance - local), "short_interval_midpoint": bool(short),
                        **({"trunk_placement_length_mm":float(total),"trunk_target_distance_mm":float(nominal)}
                           if selection.get('trunk_route_schema') else {}),
                        "direction_status": hierarchy.get("direction_status", "unavailable"),
                        "label_level": selection.get("label_level"),
                        "selection_scope":selection.get("selection_scope", "component"),
                        "conditional_level_fallback": bool(selection.get("conditional_level_fallback")),
                        "requested_label_level": selection.get("requested_label_level"),
                        "missing_connected_labels": selection.get("missing_connected_labels", [])}
                    if flow_midpoint:
                        plane.placement["flow_direction_midpoint"] = True
                    if spec["position"] in {"near","before_end","after_start"}:
                        plane.placement.update(requested_offset_mm=float(spec.get("offset_mm",5.)),
                            offset_reference=("flow_end" if spec["position"]=="before_end" else
                                              "flow_start" if spec["position"]=="after_start" else "anchor_side"))
                    if spec["position"] == "fixed_spacing":
                        plane.placement.update(requested_offset_mm=float(nominal), offset_reference="anchor_side",
                                               spacing_mm=float(spec["spacing_mm"]))
                    if "path_selection" in selection:
                        plane.placement.update(path_selection=selection["path_selection"],
                                               paths_at_level=selection.get("paths_at_level", []))
                    if selection.get('trunk_route_schema'):
                        plane.placement.update({key: value for key, value in selection.items()
                            if key.startswith('trunk_') or key in {'reference_labels', 'connected_labels',
                                'connection_id', 'connection_kind', 'selection_source', 'reference_component_extent_mm'}})
                    if selection.get('branch_route_schema'):
                        plane.placement.update({key:value for key,value in selection.items()
                            if key.startswith('branch_') or key in {'connection_id','connection_kind','connected_labels',
                                'selection_source','matched_arms','reference_labels','requested_anchor',
                                'connection_fallback','fallback_reason','fallback_endpoint'}})
                        plane.placement.update(branch_placement_length_mm=float(total),
                            branch_target_distance_mm=float(nominal))
                    if requested_spec["anchor"] == "label_connections" or requested_spec.get("when_connected_to"):
                        plane.placement.update(schema="autoflow.label_connection_placement.v1",
                            requested_anchor=requested_spec["anchor"], connection_fallback=bool(selection.get("connection_fallback")),
                            connection_id=selection.get("connection_id"), connection_kind=selection.get("connection_kind"),
                            connected_labels=selection.get("connected_labels", []), near_end=bool(arm["reverse"]))
                    if spec["position"] == "fractions":
                        plane.placement["fraction"] = float(1 - nominal / total if
                            spec.get("fraction_reference") == "flow_end" else nominal / total)
                        if spec.get("fraction_reference"):
                            plane.placement["fraction_reference"] = spec["fraction_reference"]
                    if random_range is not None:
                        plane.placement.update(position="random", fraction_range=random_range,
                                               fraction=sampled_fraction)
                    if fov and fov["status"] == "warning":
                        plane.placement["fov_boundary"] = fov
                    plane.placement["warnings"] = placement_warning_codes(plane.placement)
                    qc["placement_warnings"].extend(plane.placement["warnings"])
                    plane._label_plane_rule, plane._main_path_index = rule, main_index
                    plane._main_path_fraction = float(distance / arm["length"])
                    accepted = plane
                    break
                if accepted is None:
                    qc.setdefault("omitted_positions", []).append({"reason": failure, "placement_index": placement_index,
                        "path_index": index, "main_path_index": main_index, "anchor": spec["anchor"], "rule_trace": trace,
                        "center_mm": np.asarray(plane.center).tolist(), "normal": np.asarray(plane.normal).tolist(),
                        **support_evidence})
                else:
                    output.append(accepted)
                    record["actual_plane_count"] = 1
                    record["placement"] = accepted.placement
    qc["main_path_count"] = len(qc["selected_main_paths"])
    qc["actual_plane_count"] = len(output)
    if len(output) != qc["requested_plane_count"]:
        qc["status"] = "error"
    qc["selection_warnings"] = sorted(set(qc["selection_warnings"]))
    qc["placement_warnings"] = sorted(set(qc["placement_warnings"]))
    return output
