"""Resolve portal measurements on independent inlet arms and the common PV trunk."""

from collections import defaultdict

import networkx as nx
import numpy as np


class PortalRoutes:
    def __init__(self, branches):
        self.branches = branches
        self.context = branches.context
        self.values = {name: int(self.context.labels.get(name, 0)) for name in ('PV', 'SMV', 'SV')}
        self.regions = {}
        self.graph = self._bridge_graph()
        spacing_mm = float(self.context.trunk_spacing.min())
        self.minimum_inlet_mm = 2 * spacing_mm
        self.transition_limit_mm = 5 * spacing_mm
        self.pv = self._portal_tree()
        self.inlets = self._find_inlets()
        self.inlet_forks = self._recover_inlet_forks()
        self._anchor_inlets_at_fork()

    def _bridge_graph(self):
        """Use label spans as edges and collapse cyclic blocks for route selection."""
        ctx = self.context
        by_path = defaultdict(list)
        for value in set(self.values.values()) - {0}:
            for row in self.branches.rows(value):
                by_path[row['path_index']].append((value, row))
        labeled_endpoints = {node for rows in by_path.values() for _, row in rows
                             for node in row['nodes'] if node[1] != 'label_end'}
        raw = nx.MultiGraph()
        for index, rows in sorted(by_path.items()):
            path = ctx.paths[index]
            rows.sort(key=lambda item: item[1]['span']['sample_start'])
            before = None
            for value, row in rows:
                span = row['span']
                start, stop = span['sample_start'], span['sample_end']
                # Segment indices are local to each label. Keep boundaries
                # distinct until adjoining spans are joined below.
                u, v = (node if node[1] != 'label_end' else (*node, value) for node in row['nodes'])
                entry = exit = None
                first, last = ctx.edges[index]
                if start == 1 and first in labeled_endpoints:
                    u, entry = first, 0
                if stop == len(path) - 2 and last in labeled_endpoints:
                    v, exit = last, len(path) - 1
                if before is not None:
                    end, previous, previous_edge = before
                    if end + 1 == start:
                        u = previous
                        raw.edges[previous_edge]['last_neighbor'] = start
                        entry = end
                    elif previous != u:
                        raw.add_edge(previous, u, value=0)
                elif start and first != u:
                    raw.add_edge(first, u, value=0)
                edge = raw.add_edge(u, v, value=value, row=row, start=u, end=v,
                                    first_neighbor=entry, last_neighbor=exit)
                before = stop, v, (u, v, edge)
            if before[0] < len(path) - 1 and before[1] != last:
                raw.add_edge(before[1], last, value=0)

        # An edge with a parallel alternative is not a bridge.
        bridges = {frozenset((u, v)) for u, v in nx.bridges(nx.Graph(raw)) if raw.number_of_edges(u, v) == 1}
        cyclic = nx.Graph((u, v) for u, v in raw.edges() if frozenset((u, v)) not in bridges)
        region_of = {}
        for region in nx.connected_components(cyclic):
            node = min(region)
            self.regions[node] = set(region)
            region_of.update(dict.fromkeys(region, node))
        graph = nx.Graph()
        for u, v, edge in raw.edges(data=True):
            if edge['value'] and frozenset((u, v)) in bridges:
                a, b = region_of.get(u, u), region_of.get(v, v)
                graph.add_edge(a, b, **edge, from_node=region_of.get(edge['start'], edge['start']))
        return graph

    def _portal_tree(self):
        pv = self.values['PV']
        return self.graph.edge_subgraph((u, v) for u, v, edge in self.graph.edges(data=True)
                                        if edge['value'] == pv and not self._pv_transition(u, v, edge))

    def _pv_transition(self, u, v, edge):
        """Identify a short PV label island embedded in one inlet path."""
        if (u[1] != 'label_end' or v[1] != 'label_end'
                or edge['row']['length_mm'] > self.transition_limit_mm
                or self.graph.degree(u) != 2 or self.graph.degree(v) != 2):
            return False
        incoming = {self.values['SMV'], self.values['SV']}
        path = edge['row']['path_index']
        neighbors = (arm for node, opposite in ((u, v), (v, u))
                     for end, arm in self.graph[node].items() if end != opposite)
        return all(arm['value'] in incoming and arm['row']['path_index'] == path for arm in neighbors)

    def _arm(self, u, v):
        edge = self.graph[u][v]
        reverse = u != edge['from_node']
        arm = dict(path_index=edge['row']['path_index'], span=edge['row']['span'], reverse=reverse)
        for is_start, neighbor in ((True, edge['first_neighbor']), (False, edge['last_neighbor'])):
            if neighbor is not None:
                arm['entry_neighbour' if is_start != reverse else 'exit_neighbour'] = neighbor
        return arm

    def _find_inlets(self):
        inlets = defaultdict(list)
        smv, sv = self.values['SMV'], self.values['SV']
        incoming = {smv, sv} - {0}
        for root in self.pv:
            stack = [(root, end, frozenset()) for end, edge in self.graph[root].items()
                     if edge['value'] in incoming]
            while stack:
                start, end, upstream_labels = stack.pop()
                value = self.graph[start][end]['value']
                if value in upstream_labels:
                    continue
                used_labels = upstream_labels | {value}
                ports = [(start, end)]
                while end not in self.pv:
                    same, other = [], []
                    for next_node, edge in self.graph[end].items():
                        if next_node == start:
                            continue
                        label = edge['value']
                        if label == value:
                            same.append(next_node)
                        elif label in incoming - used_labels:
                            other.append(next_node)
                    if self.graph.degree(end) >= 3:
                        stack.extend((end, neighbor, used_labels) for neighbor in other)
                    if len(same) != 1:
                        break
                    # Measure upstream of a shared confluence, at a real
                    # outward port if its interior has alternative routes.
                    if other or end in self.regions:
                        ports.clear()
                    start, end = end, same[0]
                    ports.append((start, end))
                inlets[value].append((root, ports))
        return inlets

    def _inlet_length(self, ports):
        return sum(self.graph[u][v]['row']['length_mm'] for u, v in ports)

    def _linear_neighbor(self, start, end):
        if end in self.pv or end in self.regions or self.graph.degree(end) != 2:
            return None
        return next(node for node in self.graph[end] if node != start)

    def _fork_arm(self, start, end):
        """Verify an inlet after short label transitions on the same physical path."""
        incoming = {self.values['SMV'], self.values['SV']}
        portal_labels = set(self.values.values()) - {0}
        ports, transition_length = [], 0.
        while end not in self.pv and end not in self.regions:
            edge = self.graph[start][end]
            value, row = edge['value'], edge['row']
            ports.append((start, end))
            neighbor = self._linear_neighbor(start, end)
            next_edge = self.graph[end][neighbor] if neighbor is not None else None
            if (next_edge is not None and next_edge['value'] in portal_labels - {value}
                    and next_edge['row']['path_index'] == row['path_index']
                    and transition_length + row['length_mm'] <= self.transition_limit_mm):
                transition_length += row['length_mm']
                start, end = end, neighbor
                continue
            if value not in incoming:
                break
            length = row['length_mm']
            while next_edge is not None and next_edge['value'] == value and neighbor not in self.pv:
                ports.append((end, neighbor))
                length += next_edge['row']['length_mm']
                start, end = end, neighbor
                neighbor = self._linear_neighbor(start, end)
                next_edge = self.graph[end][neighbor] if neighbor is not None else None
            if length >= self.minimum_inlet_mm and length > transition_length:
                return value, ports
            break
        return None, None

    def _recover_inlet_forks(self):
        """Confirm a physical confluence where an inlet walk stops on a short stem."""
        by_root = defaultdict(list)
        for candidates in self.inlets.values():
            for root, ports in candidates:
                by_root[root].append(ports)
        recovered = {}
        for root, candidates in by_root.items():
            if len(candidates) != 1 or self._inlet_length(candidates[0]) >= self.minimum_inlet_mm:
                continue
            stem = candidates[0]
            previous, fork = stem[-1]
            physical = self.context.graph
            if (fork in self.pv or fork in self.regions or fork not in physical
                    or physical.degree(fork) != 3 or self.graph.degree(fork) != 3):
                continue
            arms = dict(self._fork_arm(fork, node) for node in self.graph[fork] if node != previous)
            if arms.keys() != {self.values['SMV'], self.values['SV']}:
                continue
            for entries in self.inlets.values():
                entries[:] = [(entry, ports) for entry, ports in entries if entry != root]
            for value, ports in arms.items():
                self.inlets[value].append((root, ports))
            recovered[root] = (fork, [(v, u) for u, v in reversed(stem)])
        return recovered

    def _anchor_inlets_at_fork(self):
        """Use the exact skeleton vertex when the confirmed inlets share one fork."""
        inlet_values = (self.values['SMV'], self.values['SV'])
        if self.inlet_forks or any(len(self.inlets[value]) != 1 for value in inlet_values):
            return
        roots = {self.inlets[value][0][0] for value in inlet_values}
        if not roots <= nx.node_connected_component(self.pv, next(iter(roots))):
            return
        trunk, _ = self._common_trunk(roots)
        if not trunk:
            return
        fork, down = trunk[0]
        physical = self.context.graph
        if fork not in physical or fork in self.regions or physical.degree(fork) != 3:
            return

        trunk_index = self.graph[fork][down]['row']['path_index']
        used_paths = {trunk_index}
        aligned = {}
        for value in inlet_values:
            root, ports = self.inlets[value][0]
            nodes = nx.shortest_path(self.pv, fork, root)
            prefix = list(zip(nodes, nodes[1:]))
            inlet_index = self.graph[ports[0][0]][ports[0][1]]['row']['path_index']
            prefix_length = self._inlet_length(prefix)
            if (inlet_index in used_paths or fork not in self.context.edges[inlet_index]
                    or any(self.graph[u][v]['row']['path_index'] != inlet_index for u, v in prefix)
                    or self._inlet_length(ports) <= prefix_length):
                return
            used_paths.add(inlet_index)
            aligned[value] = prefix + ports

        for value, ports in aligned.items():
            self.inlets[value] = [(fork, ports)]
        self.inlet_forks[fork] = (fork, [])

    def _selection(self, ports, value, roots, *, fork=None):
        u, v = ports[0]
        edge = self.graph[u][v]
        arm = self._arm(u, v)
        points = self.context.paths[arm['path_index']]
        span = arm['span']
        sample = span['sample_end'] if arm['reverse'] else span['sample_start']
        neighbor = arm.get('entry_neighbour')
        point = points[sample] if neighbor is None else (points[sample] + points[neighbor]) / 2
        inlet = value != self.values['PV']
        if fork is not None:
            at_start = self.context.edges[arm['path_index']][0] == fork
            endpoint = 0 if at_start else len(points) - 1
            point = points[endpoint]
            if not inlet:
                key = 'sample_start' if at_start else 'sample_end'
                arm['span'] = dict(arm['span'], **{key: endpoint})
                arm.pop('entry_neighbour', None)
        related = [self.values['PV'], value] if inlet else list(self.values.values())
        event = dict(event_id=f'portal:{u!r}:{edge["row"]["path_index"]}',
                     kind='portal_inlet' if inlet else 'portal_common_trunk',
                     group_name=edge['row']['group_name'], point_mm=point.tolist(),
                     labels=sorted(set(related) - {0}))
        if inlet:
            # The fork and its label transitions identify the inlet, while
            # placement starts in its contiguous own-label arm.
            first = 1 + max((i for i, (a, b) in enumerate(ports) if self.graph[a][b]['value'] != value), default=-1)
            ports = ports[first:]
            chain = [self._arm(a, b) for a, b in ports]
            for segment in chain:
                segment.pop('entry_neighbour', None)
                segment.pop('exit_neighbour', None)
            reference_u, reference_v = ports[0]
        else:
            chain = [arm, *(self._arm(a, b) for a, b in ports[1:])]
            reference_u, reference_v = next(((a, b) for a, b in ports if self.graph[a][b]['value'] == value), (u, v))
        reference = self.graph[reference_u][reference_v]
        choice = self.branches.selection(reference['row'], reverse=reference_u != reference['from_node'], event=event)
        choice.update(chain=chain, route_path_indices=list(dict.fromkeys(segment['path_index'] for segment in chain)),
                      branch_portal_root_count=len(roots))
        if fork is not None:
            choice['anchor_nodes'][0]['node_id'] = self.context.node_record(fork)['node_id']
            choice['branch_confluence_source'] = 'skeleton_fork'
        return choice

    def _can_flow(self, u, v):
        edge = self.graph[u][v]
        sign = edge['row']['flow_sign']
        return sign not in (-1, 1) or (sign == 1) == (u == edge['from_node'])

    def _directed_pv(self, *, allow_uncertain):
        reach = nx.DiGraph()
        reach.add_nodes_from(self.pv)
        for u, v, edge in self.pv.edges(data=True):
            if allow_uncertain or edge['row']['flow_sign'] in (-1, 1):
                reach.add_edges_from((a, b) for a, b in ((u, v), (v, u)) if self._can_flow(a, b))
        return reach

    @staticmethod
    def _shared_reach(reach, roots):
        return set.intersection(*(nx.descendants(reach, root) | {root} for root in roots))

    def _terminal_trunk(self, roots):
        """Find the continuous directed PV trunk after all observed inlets."""
        reach = self._directed_pv(allow_uncertain=False)
        shared = reach.subgraph(self._shared_reach(reach, roots))
        starts = [node for node, degree in shared.in_degree() if degree == 0]
        if len(starts) != 1:
            return []
        node, = starts
        ports = []
        while True:
            possible = [other for other in self.pv[node] if self._can_flow(node, other)]
            if len(possible) != 1 or not shared.has_edge(node, possible[0]):
                return ports
            other, = possible
            ports.append((node, other))
            node = other

    def _common_trunk(self, roots):
        # A candidate fork must be reachable from all entries. Its two
        # outgoing PV arms must be separate from every arriving route.
        forks = []
        reach = self._directed_pv(allow_uncertain=True)
        reachable = self._shared_reach(reach, roots)
        for fork in reachable:
            if self.pv.degree(fork) < 3:
                continue
            routes = [nx.shortest_path(self.pv, root, fork) for root in roots]
            arriving = {route[-2] for route in routes if len(route) > 1}
            if len(set(reach[fork]) - arriving) < 2:
                continue
            common_length = 0
            for legs in zip(*(reversed(route) for route in routes)):
                if len(set(legs)) != 1:
                    break
                common_length += 1
            chain = routes[0][-common_length:]
            if len(chain) > 1:
                forks.append((fork, chain))
        # Drop downstream forks reached through an earlier qualifying fork.
        first = [(fork, chain) for fork, chain in forks if not any(
            other != fork and all(other in nx.shortest_path(self.pv, root, fork) for root in roots)
            for other, _ in forks)]
        if len(first) != 1:
            return [], 'ambiguous_portal_confluence' if first else 'pv_first_split_not_found'
        _, chain = first[0]
        if any(node in self.regions for node in chain[1:-1]):
            return [], 'ambiguous_portal_confluence'
        return list(zip(chain, chain[1:])), ''

    def resolve(self, name, *, allow_terminal_trunk=False):
        value = self.values[name]
        if name != 'PV':
            inlets = self.inlets[value]
            return ([self._selection(ports, value, {root}, fork=self.inlet_forks.get(root, (None,))[0])
                     for root, ports in inlets],
                    '' if inlets else 'portal_inlet_not_found')
        # Ignore fragments smaller than a pair of working voxels when
        # establishing anatomical inlet evidence for the PV trunk.
        roots = {root for inlets in self.inlets.values() for root, ports in inlets
                 if self._inlet_length(ports) >= self.minimum_inlet_mm}
        if not roots:
            return [], 'portal_confluence_not_found'
        if not roots <= nx.node_connected_component(self.pv, next(iter(roots))):
            return [], 'ambiguous_portal_confluence'
        ports, reason = self._common_trunk(roots)
        if allow_terminal_trunk and reason == 'pv_first_split_not_found':
            ports = self._terminal_trunk(roots)
        if not ports:
            return [], reason
        fork, upstream = self.inlet_forks.get(ports[0][0], (None, []))
        choice = self._selection(upstream + ports, value, roots, fork=fork)
        if reason:
            choice.update(requested_anchor='portal_common_trunk', connection_fallback=True,
                          fallback_reason=reason, fallback_endpoint='downstream_terminal')
        return [choice], ''
