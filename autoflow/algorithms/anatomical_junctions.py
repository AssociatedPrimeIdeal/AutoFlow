"""Resolve anatomical ports at a real centerline junction."""
from collections import defaultdict


class JunctionArms:
    """Follow degree-two continuations before assigning an arm its vessel label."""

    def __init__(self, branches):
        self.branches = branches
        self.context = branches.context
        self.spans = defaultdict(list)
        for (path, value), spans in self.context.spans.items():
            self.spans[path].extend((value, span) for span in spans)
        for spans in self.spans.values():
            spans.sort(key=lambda item: item[1]["sample_start"])
        self._arms = None

    def _walk(self, root, node, first):
        ctx = self.context
        runs, seen = [], {root}
        previous, index = root, first
        while node not in seen:
            seen.add(node)
            reverse = ctx.edges[index][1] == previous
            rows = self.spans[index]
            runs.extend((index, value, span, reverse) for value, span in (reversed(rows) if reverse else rows))
            if ctx.graph.degree(node) != 2:
                break
            continuations = [(other, path) for _, other, path in ctx.graph.edges(node, keys=True) if path != index]
            if len(continuations) != 1 or not self.spans[continuations[0][1]]:
                break
            previous, (node, index) = node, continuations[0]
        if not runs:
            return None
        last_edge = index
        index, value, _, reverse = runs[-1]
        sign = ctx.infos[index].get("hierarchy", {}).get("flow_sign") if index < len(ctx.infos) else None
        own = [runs[-1]]
        for piece in reversed(runs[:-1]):
            if piece[1] != value or not self._adjacent(piece, own[-1]):
                break
            own.append(piece)
        direction = None if sign not in (-1, 1) else (sign == -1) == reverse
        return {"label": value, "outgoing": direction, "first_edge": first,
                "end_node": node, "last_edge": last_edge, "runs": list(reversed(own))}

    @staticmethod
    def _adjacent(left, right):
        left_path, _, left_span, left_reverse = left
        right_path, _, right_span, right_reverse = right
        if left_path == right_path:
            if left_reverse:
                return left_span["sample_start"] == right_span["sample_end"] + 1
            return left_span["sample_end"] + 1 == right_span["sample_start"]
        left_end = "touches_path_start" if left_reverse else "touches_path_end"
        right_start = "touches_path_end" if right_reverse else "touches_path_start"
        return left_span.get(left_end) and right_span.get(right_start)

    def match(self, roles):
        """Return joints with exactly one physical arm for each label/direction role."""
        if any(not labels for labels, _ in roles):
            return []
        if self._arms is None:
            ctx = self.context
            self._arms = {
                node: [arm for _, other, edge in ctx.graph.edges(node, keys=True)
                       if (arm := self._walk(node, other, edge)) is not None]
                for node in ctx.graph if ctx.graph.degree(node) >= 3
            }
        matches = []
        for node, arms in self._arms.items():
            legs = [
                [arm for arm in arms if arm["label"] in labels and arm["outgoing"] in (None, outward)]
                for labels, outward in roles
            ]
            if all(len(candidates) == 1 for candidates in legs):
                selected = [candidates[0] for candidates in legs]
                if len({arm["first_edge"] for arm in selected}) == len(roles):
                    matches.append((node, selected))
        return matches

    def has_inlet(self, node, labels, *, exclude):
        return any(arm["first_edge"] != exclude and arm["label"] in labels and arm["outgoing"] in (None, False)
                   for arm in self._arms.get(node, []))

    def selection(self, node, arms, selected, kind):
        ctx = self.context
        arm = arms[selected]
        index, value, span, reverse = arm["runs"][0]
        fork_edge = arm["first_edge"]
        fork_sample = 0 if ctx.edges[fork_edge][0] == node else -1
        row = next(row for row in self.branches.rows(value)
                   if self.branches.identity(row) == (index, span["segment_index"]))
        record = ctx.node_record(node)
        event = {
            "event_id": f"{kind}:{node!r}:{arm['first_edge']}", "kind": kind,
            "group_name": row["group_name"], "node_id": record["node_id"],
            "point_mm": ctx.paths[fork_edge][fork_sample].tolist(),
            "labels": sorted({leg["label"] for leg in arms}),
            "boundary_ports": [{"path_index": leg["first_edge"]} for leg in arms],
        }
        choice = self.branches.selection(row, reverse=reverse, event=event)
        choice["chain"] = [dict(path_index=i, span=s, reverse=r) for i, _, s, r in arm["runs"]]
        choice["route_path_indices"] = list(dict.fromkeys(leg["path_index"] for leg in choice["chain"]))
        return choice
