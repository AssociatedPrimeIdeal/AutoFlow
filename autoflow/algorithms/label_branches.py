"""Resolve label-bounded branches and anatomically confirmed routes."""

from collections import defaultdict, deque

import networkx as nx
import numpy as np

from ..plane_rules import FH_BRANCH_POLICIES, PCA_CONNECTION_ANCHORS
from ..task_control import check_cancelled
from .label_trunks import REFERENCE_LABELS


BRANCH_ANCHORS = {'label_branch', 'label_reference_branch', 'flow_inlet_branch', 'flow_outlet_branch',
                  'portal_branch', 'portal_common_trunk', 'portal_inlet', 'mca_ica_exit', 'continuous_mca_exit', 'mpa_connected_trunk', 'ba_pca_shortest_entry', 'ba_pca_medial_entry', 'pca_medial_inlet', 'continuous_pca_inlet'} | PCA_CONNECTION_ANCHORS


class LabelBranches:
    def __init__(self, context):
        self.context = context
        self.cache = {}
        self.audit = []

    def rows(self, value):
        if value in self.cache:
            return self.cache[value]
        rows = []
        for (index, label), spans in sorted(self.context.spans.items()):
            if label != value:
                continue
            for span in spans:
                row = self._interval_row(index, span)
                if row is not None:
                    rows.append(row)
        self.cache[value] = rows
        return rows

    def _interval_row(self, index, span):
        ctx = self.context
        info = ctx.infos[index] if index < len(ctx.infos) else {}
        group = str(info.get('group_name', ''))
        hierarchy = info.get('hierarchy', {})
        points = np.asarray(ctx.paths[index][span['sample_start']:span['sample_end'] + 1])
        if len(points) < 2:
            return None
        ends = tuple(ctx.edges[index][side == 'end'] if span.get('touches_path_' + side) else
                     (group, 'label_end', index, span['segment_index'], side) for side in ('start', 'end'))
        radii = ctx.trunk_radii(index, points)
        dl = np.linalg.norm(np.diff(points, axis=0), axis=1)
        support = float(np.sum(dl * (.5 * (radii[:-1] + radii[1:]) + .5 * ctx.trunk_spacing.min()) ** 2))
        return dict(path_index=index, span=span, points=points, nodes=ends, closed=ends[0] == ends[1],
                    length_mm=float(dl.sum()), support_mm3=support, flow_sign=hierarchy.get('flow_sign'),
                    direction_status=hierarchy.get('direction_status'), group_name=group)

    @staticmethod
    def identity(row):
        return row['path_index'], row['span']['segment_index']

    def extent(self, value, spans):
        rows = self.rows(value)
        network = nx.Graph()
        by_id = {self.identity(row):row for row in rows}
        for row in rows:
            network.add_edge(*row['nodes'])
        nodes = set()
        for span in spans:
            row = by_id.get((span['path_index'],span['segment_index']))
            if row:
                nodes.update(nx.node_connected_component(network,row['nodes'][0]))
        points = [row['points'] for row in rows if set(row['nodes']).intersection(nodes)]
        return float(np.ptp(np.vstack(points),axis=0).max(initial=0.)) if points else 0.

    def selection(self, row, *, reverse=False, event=None):
        span = dict(row['span'])
        arm = dict(path_index=row['path_index'], span=span, reverse=bool(reverse))
        points = row['points'][::-1] if reverse else row['points']
        result = dict(chain=[arm], anchor_nodes=[], boundary_path_indices=[],
            route_path_indices=[row['path_index']], branch_route_schema='autoflow.label_branch.v1',
            selection_scope='label',
            branch_path_index=row['path_index'], branch_segment_index=span['segment_index'],
            branch_support_mm3=row['support_mm3'], branch_length_mm=row['length_mm'],
            branch_start_point_mm=points[0].tolist(), branch_end_point_mm=points[-1].tolist(),
            branch_flow_sign=row['flow_sign'], branch_closed=bool(row['closed']))
        if event:
            result.update(connection_id=event['event_id'], connection_kind=event['kind'],
                connected_labels=event['labels'],
                anchor_nodes=[dict(group_name=event['group_name'],node_id=event.get('node_id'),
                    point_mm=event['point_mm'])],
                boundary_path_indices=sorted({p['path_index'] for p in event.get('boundary_ports',[])}),
                branch_reference_component_extent_mm=event.get('reference_component_extent_mm'))
        return result

    def targets(self, selection, spec):
        arm = selection['chain'][0]
        points = self.context.paths[arm['path_index']][arm['span']['sample_start']:arm['span']['sample_end']+1]
        points = points[::-1] if arm['reverse'] else points
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        length = arc[-1]
        distances = [length*f for f in spec['fractions']] if spec['position']=='fractions' else [spec.get('offset_mm',5.)]
        if spec['position']=='before_end':
            distances = [length-spec.get('offset_mm',5.)]
        if spec.get('fraction_reference')=='flow_end':
            distances = [length-d for d in distances]
        if spec['position'] != 'fractions' and spec.get('offset_mm', 5.) > length:
            distances = [length / 2]
        if any(d<0 or d>length for d in distances):
            return None
        locations, normals = [], []
        for distance in distances:
            locations.append([np.interp(distance,arc,points[:,axis]) for axis in range(3)])
            lo,hi = max(0.,distance-.5),min(length,distance+.5)
            normal = np.array([np.interp(hi,arc,points[:,axis])-np.interp(lo,arc,points[:,axis]) for axis in range(3)])
            normals.append(normal/max(np.linalg.norm(normal),1e-12))
        return np.asarray(locations),np.asarray(normals)

    def choose(self, choices, spec, reason='no_label_branch'):
        if not choices:
            return [],reason
        outlet = spec['anchor'] == 'flow_outlet_branch'
        endpoint_selection = 'outlet_selection' if outlet else 'inlet_selection'
        mode = spec.get(endpoint_selection)
        if mode in {'lowest_z', 'highest_fh', 'leftmost', 'rightmost', 'anterior'}:
            point = 'branch_end_point_mm' if outlet else 'branch_start_point_mm'
            # The normalized geometry axes are LR, AP, FH.
            axis = {'lowest_z': 2, 'highest_fh': 2, 'anterior': 1}.get(mode, 0)
            extreme = max if mode in {'highest_fh', 'rightmost'} else min
            target = extreme(row[point][axis] for row in choices)
            choices = [row for row in choices if abs(row[point][axis] - target) <= 1e-6]
            detail = {'lowest_z': 'minimum_z_mm', 'highest_fh': 'maximum_fh_mm',
                      'anterior': 'minimum_y_mm'}.get(mode, 'selected_x_mm')
            self.audit.append({endpoint_selection: mode, detail: target, 'candidate_count': len(choices)})
        policy = spec.get('path_selection','unique')
        if policy in FH_BRANCH_POLICIES:
            eligible = []
            for candidate in choices:
                delta = np.abs(np.asarray(candidate['branch_end_point_mm']) -
                               np.asarray(candidate['branch_start_point_mm']))
                if policy == 'hf_longest' and (delta[2] <= 1e-8 or delta[2] + 1e-8 < max(delta[0], delta[1])):
                    continue
                candidate['branch_hf_span_mm'] = float(delta[2])
                eligible.append(candidate)
            self.audit.append(dict(hf_candidates=[dict(path_index=c['branch_path_index'],
                length_mm=c['branch_length_mm'],hf_span_mm=c['branch_hf_span_mm']) for c in eligible]))
            if not eligible:
                return [], 'hf_branch_not_found'
            hf_span = max(c['branch_hf_span_mm'] for c in eligible)
            tied = [c for c in eligible if abs(c['branch_hf_span_mm'] - hf_span) <= 1e-6]
            longest = max(c['branch_length_mm'] for c in tied)
            tied = [c for c in tied if abs(c['branch_length_mm'] - longest) <= 1e-6]
            return (tied, '') if len(tied) == 1 else ([], 'ambiguous_label_branch')
        if policy=='all':
            return choices,''
        if policy=='unique':
            return (choices,'') if len(choices)==1 else ([], 'ambiguous_label_branch')
        choices.sort(key=lambda row:(-row['branch_support_mm3'],-row['branch_length_mm'],
            tuple(row['branch_start_point_mm']),tuple(row['branch_end_point_mm'])))
        best = choices[0]
        first = self.targets(best,spec)
        for other in choices[1:]:
            if other['branch_support_mm3'] < .9*best['branch_support_mm3']:
                break
            second = self.targets(other,spec)
            if first is None or second is None:
                return [],'ambiguous_label_branch'
            shifts = np.linalg.norm(first[0]-second[0],axis=1)
            angles = np.degrees(np.arccos(np.clip(np.abs(np.sum(first[1]*second[1],axis=1)),0.,1.)))
            radii = self.context.trunk_radii(best['branch_path_index'],first[0])
            if np.any(shifts>np.maximum(2*self.context.trunk_spacing.max(),radii)) or np.any(angles>30.):
                self.audit.append(dict(reason='ambiguous_label_branch',target_shift_mm=float(shifts.max()),
                    normal_angle_deg=float(angles.max())))
                return [],'ambiguous_label_branch'
        return [best],''

    def volume_connections(self, rows, value, expected):
        ctx = self.context
        if ctx.trunk_segmentation is None:
            return [],0
        volume = np.asarray(ctx.trunk_segmentation)
        shape = np.asarray(volume.shape)
        steps = np.vstack((np.eye(3,dtype=int),-np.eye(3,dtype=int)))
        threshold = 2*float(ctx.trunk_spacing.min())
        choices, weak = [],0
        for row in rows:
            for reverse,point in ((False,row['points'][0]),(True,row['points'][-1])):
                voxel = np.rint((point-np.asarray(ctx.trunk_origin))/ctx.trunk_spacing).astype(int)
                if np.any(voxel<0) or np.any(voxel>=shape) or volume[tuple(voxel)]!=value:
                    continue
                for step in steps:
                    neighbor = voxel+step
                    if np.any(neighbor<0) or np.any(neighbor>=shape):
                        continue
                    label = int(volume[tuple(neighbor)])
                    if label not in expected:
                        continue
                    seen = {tuple(neighbor)};queue = deque(seen)
                    lo = neighbor.copy();hi = neighbor.copy();extent = 0.
                    while queue and extent<threshold:
                        check_cancelled()
                        current = np.asarray(queue.popleft())
                        for direction in steps:
                            test = current+direction;key = tuple(test)
                            if key in seen or np.any(test<0) or np.any(test>=shape) or volume[key]!=label:
                                continue
                            seen.add(key);queue.append(key)
                            lo = np.minimum(lo,test);hi = np.maximum(hi,test)
                            extent = float(np.max((hi-lo)*ctx.trunk_spacing))
                            if extent>=threshold:
                                break
                    if extent<threshold:
                        weak += 1
                        continue
                    event = dict(event_id='volume_interface:'+repr(row['nodes'][int(reverse)]),
                        kind='label_volume_interface',labels=sorted((value,label)),point_mm=point.tolist(),
                        group_name=row['group_name'],boundary_ports=[],reference_component_extent_mm=extent)
                    choices.append((row,reverse,event))
        return choices,weak

    def references(self, name, value, spec):
        ctx, rows = self.context,self.rows(value)
        reference_labels = spec.get("reference_labels", REFERENCE_LABELS.get(name, ()))
        expected = {int(ctx.labels[token]) for token in reference_labels if token in ctx.labels}
        graph_choices = self._arterial_junctions(name) if name in {"LMCA", "RMCA", "ACA"} else []
        if graph_choices and spec["anchor"] == "mca_ica_exit":
            return self.choose(graph_choices, spec, "mca_exit_not_found")
        by_id = {self.identity(row):row for row in rows}
        candidates, weak = [],0
        for source in ctx.observed_connections()[0]:
            foreign = expected.intersection(source['labels'])
            if not foreign or value not in source['selected']:
                continue
            extent = max((self.extent(label,[s for s,_ in source['selected'].get(label,[])]) for label in foreign),default=0.)
            if extent < 2*float(ctx.trunk_spacing.min()):
                weak += 1
                continue
            event = dict(source,reference_component_extent_mm=extent)
            if name == 'ACA' and source['kind'] == 'junction_region':
                # A grouped junction also lists downstream continuing arms. Select
                # the actual parent/ACA transitions on its individual boundary paths.
                for port in source['boundary_ports']:
                    if value not in port['labels'] or not expected.intersection(port['labels']):
                        continue
                    reverse = port['labels'][0] == value
                    distance_key = 'end_distance_mm' if reverse else 'start_distance_mm'
                    target = port['distance_mm']
                    options = [r for r in rows if r['path_index'] == port['path_index'] and
                               (r['span'][distance_key] <= target if reverse else r['span'][distance_key] >= target)]
                    if options:
                        row = min(options, key=lambda r: abs(r['span'][distance_key] - target))
                        candidates.append((row, reverse, dict(event, labels=port['labels'],
                            point_mm=port['point_mm'], boundary_ports=[port], kind='label_boundary')))
                continue
            for span,reverse in source['selected'][value]:
                row = by_id.get((span['path_index'],span['segment_index']))
                if row:
                    candidates.append((row,reverse,event))
        if not spec.get("_topological_only") and (spec["anchor"] != "mca_ica_exit" or not candidates):
            volume, volume_weak = self.volume_connections(rows, value, expected)
            candidates.extend(volume)
            weak += volume_weak
        unique = {}
        for row,reverse,event in candidates:
            if name == "ACA" and self._enclosed_reference(row, reverse, value, expected):
                continue
            key = self.identity(row)+(bool(reverse),)
            priority = (event['kind']=='junction_region',event['kind']!='label_volume_interface',len(event['labels']))
            if key not in unique or priority>unique[key][0]:
                unique[key] = priority,self.selection(row,reverse=reverse,event=event)
        choices = [item[1] for item in unique.values()]
        self.audit.append({"reference_candidates": [
            {"path_index": c["branch_path_index"], "segment_index": c["branch_segment_index"],
             "kind": c["connection_kind"], "labels": c["connected_labels"],
             "connection_mm": c["anchor_nodes"][0]["point_mm"]}
            for c in choices
        ]})
        for selection in choices:
            selection['reference_labels'] = list(reference_labels)
        if name == 'ACA':
            by_path = defaultdict(list)
            known = {candidate["branch_path_index"] for candidate in graph_choices}
            for candidate in graph_choices + [c for c in choices if c["branch_path_index"] not in known]:
                by_path[candidate['branch_path_index']].append(candidate)
            choices = []
            ambiguous = 0
            for options in by_path.values():
                if len(options) > 1:
                    # Both ends (or separate spans) touch a parent on the same path.
                    options = [c for c in options if c['branch_flow_sign'] in (-1, 1)
                               and c['chain'][0]['reverse'] == (c['branch_flow_sign'] == -1)]
                if len(options) == 1:
                    choices.extend(options)
                else:
                    ambiguous += 1
            if ambiguous:
                self.audit.append(dict(failed_origins=ambiguous))
                if not choices or spec.get('path_selection') == 'all':
                    return choices, 'ambiguous_label_branch'
        if spec["anchor"] == "mca_ica_exit":
            if not choices:
                return [], 'label_reference_too_short' if weak else 'label_reference_not_found'
            return self.choose(choices, spec, 'mca_exit_not_found')
        if spec.get('path_selection')=='all':
            return choices, '' if choices else 'label_reference_too_short' if weak else 'label_reference_not_found'
        return self.choose(choices,spec,'label_reference_too_short' if weak else 'label_reference_not_found')

    def _junction_options(self, roles, selected, kind):
        from .anatomical_junctions import JunctionArms

        if "junction_arms" not in self.cache:
            self.cache["junction_arms"] = JunctionArms(self)
        junctions = self.cache["junction_arms"]
        values = [{int(self.context.labels[name]) for name in names if name in self.context.labels}
                  for names, _ in roles]
        matches = junctions.match([(labels, outward) for labels, (_, outward) in zip(values, roles)])
        options = []
        for node, arms in matches:
            choice = junctions.selection(node, arms, selected, kind)
            choice["path_selection"] = "anatomical_junction"
            self.audit.append(dict(junction=self.context.node_record(node), ports=[
                dict(label=arm["label"], path_index=arm["first_edge"], outgoing=arm["outgoing"])
                for arm in arms], selected_path=choice["branch_path_index"]))
            options.append((choice, arms))
        return options

    def _arterial_junctions(self, name):
        choices = []
        for mca, pca in (("LMCA", "LPCA"), ("RMCA", "RPCA")):
            if name not in (mca, "ACA"):
                continue
            carotid = REFERENCE_LABELS[mca]
            third = (("ACA",), (pca,)) if name == mca else (("ACA",),)
            for other in third:
                options = self._junction_options(
                    [(carotid, False), ((mca,), True), (other, True)],
                    1 if name == mca else 2,
                    "ica_mca_mixed_junction_exit" if name == mca else "ica_aca_junction_exit",
                )
                for choice, arms in options:
                    choice.update(reference_labels=list(carotid),
                                  branch_ica_connection_path_index=arms[0]["first_edge"])
                    choices.append(choice)
                # A PCA connection can branch from the ICA before its true MCA/ACA split.
                if options:
                    break
        return list({(c["branch_path_index"], c["branch_segment_index"], c["chain"][0]["reverse"]): c
                     for c in choices}.values())

    def _local_inlet_candidates(self, choice, rows):
        """Find sustained label intervals immediately attached to an arterial entry."""
        minimum_mm = 2 * float(self.context.trunk_spacing.min())
        if len(choice["chain"]) != 1 or choice["branch_length_mm"] >= minimum_mm:
            return [choice]

        stem, = choice["chain"]
        reverse, index = stem["reverse"], stem["path_index"]
        if not stem["span"].get("touches_path_start" if reverse else "touches_path_end"):
            return []
        node = self.context.edges[index][not reverse]
        outlets = [
            row for row in rows
            if row["path_index"] != index and not row["closed"]
            and row["length_mm"] >= minimum_mm and row["flow_sign"] in (-1, 1)
            and row["nodes"][row["flow_sign"] == -1] == node
        ]
        self.audit.append(dict(inlet_stem_path_index=index,
            local_outlet_path_indices=[row["path_index"] for row in outlets]))
        return [
            {
                **choice, **self.selection(row, reverse=row["flow_sign"] == -1),
                "anchor_nodes": choice["anchor_nodes"],
                "boundary_path_indices": choice["boundary_path_indices"],
                "branch_entry_point_mm": choice.get("branch_entry_point_mm", choice["branch_start_point_mm"]),
                "branch_inlet_stem_path_index": index,
            }
            for row in outlets
        ]

    def _local_inlet_segment(self, choice, rows):
        candidates = self._local_inlet_candidates(choice, rows)
        return candidates[0] if len(candidates) == 1 else None

    def _enclosed_reference(self, row, reverse, value, reference):
        """A label island on an arm is not an independent parent vessel."""
        index = row["path_index"]
        spans = [(span["sample_start"], span["sample_end"], label)
                 for label, span in self.cache["junction_arms"].spans[index]]
        target = row["span"]["sample_start"], row["span"]["sample_end"], value
        for left, island, right in zip(spans, spans[1:], spans[2:]):
            if island[2] in reference and left[2] == right[2] == value:
                contiguous = left[1] + 1 == island[0] and island[1] + 1 == right[0]
                if contiguous and (left if reverse else right) == target:
                    return True
        return False

    def pulmonary_trunk(self, value):
        """Follow the daughter-bearing graph arms back to the MPA trunk."""
        ctx = self.context
        daughter_labels = {ctx.labels[name] for name in ('LPA', 'RPA') if name in ctx.labels}
        daughter_paths = set()
        daughter_samples, daughter_nodes = defaultdict(set), defaultdict(set)
        for (path, label), spans in ctx.spans.items():
            if label not in daughter_labels:
                continue
            daughter_paths.add(path)
            for span in spans:
                for end, side in enumerate(('start', 'end')):
                    sample = span['sample_' + side]
                    daughter_samples[path, end, sample].add((label, path))
                    if span['touches_path_' + side]:
                        daughter_nodes[ctx.edges[path][end]].add((label, path))

        rows = [row for row in self.rows(value) if not row['closed']]
        at_node = defaultdict(list)
        for index, row in enumerate(rows):
            for end, node in enumerate(row['nodes']):
                if node in ctx.graph:
                    at_node[node].append((index, end))

        choices = {}
        for index, row in enumerate(rows):
            path, span = row['path_index'], row['span']
            for end, node in enumerate(row['nodes']):
                sample = span['sample_end'] + 1 if end else span['sample_start'] - 1
                same_path = daughter_samples.get((path, 1 - end, sample), set())
                at_junction = {ref for ref in daughter_nodes.get(node, ()) if ref[1] != path}
                if not same_path and not at_junction:
                    continue

                # Daughter paths can start with an MPA prefix. Follow that
                # prefix to the separate, daughter-free trunk at its other end.
                trunks = []
                if same_path and not at_junction:
                    trunks = [(other, side) for other, side in at_node.get(row['nodes'][1 - end], ())
                              if rows[other]['path_index'] not in daughter_paths]
                for key in trunks or [(index, end)]:
                    choice = choices.setdefault(key, dict(refs=set(), separate=False, neighbour=None))
                    choice['refs'].update(same_path | at_junction)
                    choice['separate'] |= bool(trunks or (at_junction and path not in daughter_paths))
                    if same_path and key == (index, end):
                        choice['neighbour'] = sample

        if not choices:
            return [], 'mpa_daughter_connection_not_found'

        def rank(choice):
            return choice['separate'], len({label for label, _ in choice['refs']})

        best_rank = max(map(rank, choices.values()))
        best = [key for key, choice in choices.items() if rank(choice) == best_rank]
        self.audit.append(dict(pulmonary_trunk_candidates=[
            dict(path_index=rows[index]['path_index'], segment_index=rows[index]['span']['segment_index'],
                 connection_at_path_end=bool(end), separate_trunk=choice['separate'],
                 daughter_paths=sorted({path for _, path in choice['refs']}),
                 daughter_labels=sorted({label for label, _ in choice['refs']}))
            for (index, end), choice in choices.items()]))
        if len(best) != 1:
            return [], 'ambiguous_mpa_daughter_connection'

        index, end = best[0]
        row, choice = rows[index], choices[best[0]]
        path, segment = self.identity(row)
        kind = 'pulmonary_trunk_junction' if choice['separate'] else 'pulmonary_label_boundary'
        node = row['nodes'][end]
        event = dict(event_id=f'MPA:{path}:{segment}:{end}', kind=kind,
                     group_name=row['group_name'], labels=sorted({value} | {label for label, _ in choice['refs']}),
                     node_id=node[2] if node[1] == 'node' else None,
                     point_mm=row['points'][-1 if end else 0].tolist(),
                     boundary_ports=[dict(path_index=i) for i in sorted({i for _, i in choice['refs']})])
        selection = self.selection(row, reverse=end, event=event)
        selection['reference_labels'] = ['LPA', 'RPA']
        if choice['neighbour'] is not None:
            selection['chain'][0]['entry_neighbour'] = choice['neighbour']
        return [selection], ''

    def medial_ba_pca(self, name, value, *, rank_fork_entries, anterior=False):
        """Rank direct BA/PCA interfaces on physical fork arms in patient LR coordinates."""
        ctx = self.context
        ba = ctx.labels.get('BA')
        if ba is None or name not in {'LPCA', 'RPCA'}:
            return [], 'ba_pca_fork_not_found'

        # Edges can cross the label boundary before reaching the graph node.
        # Use exact sample indices so a background gap or third vessel breaks contact.
        ba_ends = {}
        ba_at_node = defaultdict(set)
        for (index, label), spans in ctx.spans.items():
            if label != ba:
                continue
            last = len(ctx.paths[index]) - 1
            for span in spans:
                lo, hi = span['sample_start'], span['sample_end']
                ba_ends[index, False, hi] = lo == 0
                ba_ends[index, True, lo] = hi == last
                for side, at_node in enumerate((lo == 0, hi == last)):
                    if at_node:
                        ba_at_node[ctx.edges[index][side]].add(index)

        choices = []
        for row in self.rows(value):
            index, span = row['path_index'], row['span']
            path, nodes = ctx.paths[index], ctx.edges[index]
            last = len(path) - 1
            limits = (span['sample_start'], span['sample_end'])
            for side, sample in enumerate(limits):
                reverse = bool(side)
                near, far = nodes[side], nodes[1 - side]
                near_fork = ctx.graph.degree(near) >= 3
                neighbour = sample + (1 if reverse else -1)
                other_ba = ba_at_node[near] - {index}
                at_node = neighbour < 0 or neighbour > last
                if at_node:
                    if not near_fork or not other_ba:
                        continue
                    fork, point = near, path[sample]
                else:
                    reaches_node = ba_ends.get((index, reverse, neighbour))
                    if reaches_node is None:
                        # A fork node may be the only BA sample on the PCA arm.
                        if not (near_fork and other_ba and neighbour == (last if reverse else 0)):
                            continue
                        from .planes import _sample_path_labels
                        if ctx.trunk_segmentation is None or _sample_path_labels(
                                path[[neighbour]], ctx.trunk_segmentation, ctx.trunk_spacing, ctx.trunk_origin)[0] != ba:
                            continue
                        reaches_node = True
                    if near_fork and reaches_node:
                        fork = near
                    elif ctx.graph.degree(far) >= 3 and limits[1 - side] == (0 if reverse else last):
                        fork = far
                    else:
                        continue
                    point = (path[sample] + path[neighbour]) / 2

                choice = self.selection(row, reverse=reverse)
                if not at_node:
                    choice['chain'][0]['entry_neighbour'] = neighbour
                choice.update(branch_entry_point_mm=point.tolist(), reference_labels=['BA'],
                              connected_labels=sorted((int(ba), value)),
                              connection_kind='ba_pca_fork', anchor_nodes=[ctx.node_record(fork)],
                              boundary_path_indices=[index])
                fork_point = path[0] if fork == nodes[0] else path[-1]
                choice['branch_fork_point_mm'] = fork_point.tolist()
                if anterior:
                    arc = ctx.cums[index]
                    at_entry = arc[sample] if at_node else (arc[sample] + arc[neighbour]) / 2
                    at_fork = 0. if fork == nodes[0] else arc[-1]
                    choice['branch_fork_to_entry_mm'] = float(abs(at_entry - at_fork))
                choices.append(choice)

        self.audit.append(dict(ba_pca_entries=[
            dict(path_index=c['branch_path_index'], segment_index=c['branch_segment_index'],
                 entry_mm=c['branch_entry_point_mm'], fork=c['anchor_nodes'][0],
                 fork_mm=c['branch_fork_point_mm']) for c in choices]))
        if not choices:
            return [], 'ba_pca_fork_not_found'
        if anterior:
            local_limit = 8 * float(ctx.trunk_spacing.min())
            eligible = [c for c in choices if c['branch_fork_to_entry_mm'] <= local_limit
                        and c['branch_length_mm'] >= 2 * float(ctx.trunk_spacing.min())]
            self.audit.append(dict(lpca_junction_search_mm=local_limit,
                rejected_lpca_entries=[dict(path_index=c['branch_path_index'], fork_to_entry_mm=c['branch_fork_to_entry_mm'])
                                       for c in choices if c not in eligible]))
            if not eligible:
                return [], 'ba_pca_fork_not_found'
            front = min(c['branch_entry_point_mm'][1] for c in eligible)
            selected = [c for c in eligible if abs(c['branch_entry_point_mm'][1] - front) <= 1e-6]
            return (selected, '') if len(selected) == 1 else ([], 'ambiguous_ba_pca_entry')
        if rank_fork_entries and name == 'LPCA':
            # Locate the most medial physical BA fork before comparing its exits.
            medial_x = max(c['branch_fork_point_mm'][0] for c in choices)
            choices = [c for c in choices if abs(c['branch_fork_point_mm'][0] - medial_x) <= 1e-6]
            highest_z = max(c['branch_entry_point_mm'][2] for c in choices)
            choices = [c for c in choices if abs(c['branch_entry_point_mm'][2] - highest_z) <= 1e-6]
        medial = (max if name == 'LPCA' else min)(c['branch_entry_point_mm'][0] for c in choices)
        selected = [c for c in choices if abs(c['branch_entry_point_mm'][0] - medial) <= 1e-6]
        if rank_fork_entries and name == 'RPCA' and len(selected) > 1:
            highest_z = max(c['branch_entry_point_mm'][2] for c in selected)
            selected = [c for c in selected if abs(c['branch_entry_point_mm'][2] - highest_z) <= 1e-6]
        return (selected, '') if len(selected) == 1 else ([], 'ambiguous_ba_pca_entry')

    def portal(self, spec):
        matches,reason = self.context.match('portal_confluence','PV')
        reason = {'landmark_not_found':'portal_confluence_not_found',
                  'ambiguous_landmark':'ambiguous_portal_confluence'}.get(reason,reason)
        value = int(self.context.labels.get('PV',0))
        by_id = {self.identity(row):row for row in self.rows(value)}
        choices = []
        for match in matches:
            if any(self.extent(int(self.context.labels[name]),[match['arms'][name]['span']]) <
                   2*float(self.context.trunk_spacing.min()) for name in ('SMV','SV')):
                reason = 'label_reference_too_short'
                continue
            arm = match['arms']['PV']
            row = by_id[(arm['path_index'],arm['span']['segment_index'])]
            point = self.context.paths[arm['path_index']][-1 if arm['reverse'] else 0]
            event = dict(event_id='portal_confluence:'+repr(match['nodes']),kind='portal_confluence_branch',
                labels=sorted(int(self.context.labels[name]) for name in ('SMV','SV','PV')),
                group_name=row['group_name'],point_mm=np.asarray(point).tolist(),boundary_ports=[])
            selection = self.selection(row,reverse=arm['reverse'],event=event)
            selection['reference_labels'] = ['SMV','SV']
            selection['matched_arms'] = {name:arm['path_index'] for name,arm in match['arms'].items()}
            choices.append(selection)
        return self.choose(choices,spec,reason or 'portal_confluence_not_found')

    def portal_routes(self, name, spec):
        from .portal_routes import PortalRoutes

        names = ("SMV", "SV", "PV")
        kind = "portal_common_trunk" if name == "PV" else "portal_inlet"
        options = self._junction_options([((v,), v == "PV") for v in names], names.index(name), kind)
        if len(options) == 1:
            choice, arms = options[0]
            next_node = arms[2]["end_node"]
            inlet_labels = {self.context.labels.get(v) for v in names[:2]}
            further_inlet = self.cache["junction_arms"].has_inlet(next_node, inlet_labels,
                exclude=arms[2]["last_edge"])
            terminal = self.context.graph.degree(next_node) < 3
            fallback_enabled = spec.get("connection_fallback") == "flow_endpoint"
            if not further_inlet and (name != "PV" or not terminal or fallback_enabled):
                choice["branch_confluence_source"] = "skeleton_fork"
                choice["branch_portal_root_count"] = 1
                if name == "PV" and terminal:
                    choice.update(connection_fallback=True, fallback_reason="pv_first_split_not_found",
                                  requested_anchor=spec["anchor"], fallback_endpoint="downstream_terminal")
                return [choice], ""
        if 'portal_routes' not in self.cache:
            self.cache['portal_routes'] = PortalRoutes(self)
        routes = self.cache['portal_routes']
        choices, reason = routes.resolve(name, allow_terminal_trunk=spec.get('connection_fallback') == 'flow_endpoint')
        self.audit.append(dict(portal_inlets={key: len(routes.inlets[value])
                                               for key, value in routes.values.items() if key != 'PV'},
                               portal_cyclic_blocks=len(routes.regions),
                               selected_routes=[choice['route_path_indices'] for choice in choices]))
        return choices, reason

    def _pv_downstream_of_outlet(self, choice):
        from .planes import _sample_path_labels

        ctx = self.context
        pv = ctx.labels.get('PV')
        if pv is None or ctx.trunk_segmentation is None:
            return False
        arm = choice['chain'][0]
        index = arm['path_index']
        points, arc = ctx.paths[index], ctx.cums[index]
        reverse = arm['reverse']
        end = arm['span']['sample_start' if reverse else 'sample_end']
        step = -1 if reverse else 1
        ahead = np.arange(end + step, -1 if reverse else len(points), step)
        ahead = ahead[np.abs(arc[ahead] - arc[end]) <= 2 * ctx.trunk_spacing.min()]
        labels = _sample_path_labels(points[ahead], ctx.trunk_segmentation,
                                     ctx.trunk_spacing, ctx.trunk_origin)
        first = next((label for label in labels if label > 0), None)
        return first == pv

    def _flow_endpoint_choices(self, rows, inlet, provenance):
        incoming, outgoing, uncertain = defaultdict(set), defaultdict(set), defaultdict(set)
        for index, row in enumerate(rows):
            if row['flow_sign'] in (-1, 1):
                u, v = row['nodes'][::row['flow_sign']]
                outgoing[u].add(index); incoming[v].add(index)
            else:
                for node in row['nodes']:
                    uncertain[node].add(index)
        choices = []
        for index, row in enumerate(rows):
            if row['flow_sign'] not in (-1, 1):
                continue
            reverse = row['flow_sign'] == -1
            endpoint = row['nodes'][int(reverse) if inlet else int(not reverse)]
            neighbours = incoming[endpoint] if inlet else outgoing[endpoint]
            if neighbours or uncertain[endpoint]-{index}:
                continue
            selection = self.selection(row, reverse=reverse)
            selection.update(provenance)
            choices.append(selection)
        return choices

    def _prefer_portal_outlets(self, choices):
        if len(choices) <= 1:
            return choices
        preferred = [choice for choice in choices if self._pv_downstream_of_outlet(choice)]
        self.audit.append(dict(portal_outlet_candidates=len(choices),
                               outlet_candidates_leading_to_pv=len(preferred)))
        return preferred or choices

    def flow_endpoint_fallback(self, name, value, spec, missing_reason):
        inlet = name not in {"SMV", "SV"}
        endpoint_name = 'flow_start' if inlet else 'flow_end'
        portal = spec['anchor'] == 'portal_inlet'
        effective = {key: item for key, item in spec.items() if key != 'connection_fallback'}
        effective.update(path_selection='unique', anchor='flow_inlet_branch' if inlet else 'label_branch')
        if inlet:
            if effective['position'] in {'fractions', 'random'}:
                effective['fraction_reference'] = 'flow_start'
        elif portal and spec['position'] == 'fractions':
            effective['fraction_reference'] = 'flow_end'
        else:
            effective['position'] = 'before_end'
        provenance = dict(placement_spec=effective, connection_fallback=True,
            requested_anchor=spec['anchor'], fallback_reason=missing_reason, fallback_endpoint=endpoint_name,
            branch_selection_anchor='flow_inlet_branch' if inlet else 'flow_outlet_branch')
        rows = self.rows(value)
        choices = self._flow_endpoint_choices(rows, inlet, provenance)
        if portal:
            choices = self._prefer_portal_outlets(choices)
        missing = ('flow_direction_unavailable' if rows and not any(row['flow_sign'] in (-1, 1) for row in rows)
                   else 'flow_endpoint_branch_not_found')
        chosen, reason = self.choose(choices, effective, missing)
        point_key = 'branch_start_point_mm' if inlet else 'branch_end_point_mm'
        self.audit.append(dict(connection_fallback='flow_endpoint', fallback_reason=missing_reason,
            endpoint=endpoint_name, candidate_count=len(choices), selected_count=len(chosen), reason=reason,
            endpoint_candidates=[dict(path_index=choice['branch_path_index'],
                segment_index=choice['branch_segment_index'], point_mm=choice[point_key]) for choice in choices]))
        return chosen, reason

    def resolve(self, name, spec, *, is_supported=None):
        self.audit = []
        value = int(self.context.labels.get(name,int(name) if str(name).isdigit() else 0))
        rows = self.rows(value)
        self.audit.append(dict(candidates=[dict(path_index=row['path_index'],segment_index=row['span']['segment_index'],
            length_mm=row['length_mm'],support_mm3=row['support_mm3'],closed=row['closed'],
            flow_sign=row['flow_sign']) for row in rows]))
        anchor = spec['anchor']
        if anchor == 'mpa_connected_trunk':
            options = self._junction_options([(("MPA",), False), (("LPA",), True), (("RPA",), True)],
                                             0, "mpa_pa_split")
            choices, reason = ([options[0][0]], "") if len(options) == 1 else self.pulmonary_trunk(value)
            if reason == 'mpa_daughter_connection_not_found' and spec.get('connection_fallback', 'flow_endpoint') == 'flow_endpoint':
                connection_audit = self.audit
                effective = dict(spec, anchor='flow_outlet_branch', scope='label',
                                 path_selection='unique', fraction_reference='flow_end')
                choices, outcome = self.resolve(name, effective)
                self.audit = connection_audit + [dict(connection_fallback='flow_outlet_branch',
                    fallback_reason=reason, selected_count=len(choices))] + self.audit
                for selection in choices:
                    selection.update(placement_spec=effective, requested_anchor=anchor,
                        connection_fallback=True, fallback_reason=reason, fallback_endpoint='flow_end')
                return choices, outcome
        elif anchor == 'pca_medial_inlet':
            from .ba_pca import independent_pca_inlet

            choices, reason = independent_pca_inlet(self, name, value, spec)
        elif anchor == 'continuous_pca_inlet':
            from .pca_trunks import continuous_pca_inlet

            choices, reason = continuous_pca_inlet(self, name, value, spec, is_supported)
        elif anchor == 'ba_pca_medial_entry':
            from .ba_pca import medial_pca_entry

            choices, reason = medial_pca_entry(self, name, value, spec)
        elif anchor == 'ba_pca_shortest_entry':
            from .ba_pca import shortest_ba_pca_entry
            choices, reason = shortest_ba_pca_entry(self, value)
            if not choices and reason in {"ba_root_not_found", "ba_pca_entry_unreachable"} and spec.get("connection_fallback") == "flow_endpoint":
                parents = ("LICA", "LCarotid") if name == "LPCA" else ("RICA",)
                alternate, outcome = self.references(name, value, dict(spec, anchor="label_reference_branch",
                    reference_labels=parents, _topological_only=True))
                if alternate:
                    for choice in alternate:
                        choice.update(connection_fallback=True, fallback_reason=reason,
                                      requested_anchor=anchor)
                    choices, reason = alternate, ""
                elif outcome == "ambiguous_label_branch":
                    reason = outcome
        elif anchor in PCA_CONNECTION_ANCHORS:
            choices, reason = self.medial_ba_pca(name, value, rank_fork_entries=anchor == 'ba_pca_fork_entry',
                                                anterior=anchor == 'ba_lpca_anterior_entry')
            if not choices and spec.get('connection_fallback') == 'flow_endpoint':
                choices, reason = self.flow_endpoint_fallback(name, value, spec, reason)
        elif anchor == 'portal_branch':
            choices, reason = self.portal(spec)
        elif anchor in {'portal_common_trunk', 'portal_inlet'}:
            choices, reason = self.portal_routes(name, spec)
        elif anchor == "continuous_mca_exit":
            choices, reason = self.references(name, value, dict(spec, anchor="mca_ica_exit"))
            choices = [self._local_inlet_segment(choice, rows) or choice for choice in choices]
        elif anchor in {'label_reference_branch', 'mca_ica_exit'}:
            choices,reason = self.references(name,value,spec)
        elif name == "BA" and spec.get("path_selection") == "hf_longest" and (options := self._junction_options(
                [(("LVA",), False), (("RVA",), False), (("BA",), True)], 2, "vertebral_confluence")):
            choices, reason = ([options[0][0]], "") if len(options) == 1 else ([], "ambiguous_label_branch")
        elif spec.get('path_selection') == 'lowest_fh_endpoint':
            endpoints = [(float(row['points'][end][2]), row, end)
                         for row in rows if not row['closed'] for end in (0, -1)]
            if endpoints:
                lowest = min(fh for fh, _, _ in endpoints)
                tied = [(row, end) for fh, row, end in endpoints if abs(fh - lowest) <= 1e-6]
                self.audit.append(dict(minimum_fh_mm=lowest, tied_endpoints=[
                    dict(path_index=row['path_index'], segment_index=row['span']['segment_index'], at_path_end=end == -1)
                    for row, end in tied]))
                choices = [self.selection(tied[0][0], reverse=tied[0][1] == -1)] if len(tied) == 1 else []
                reason = '' if choices else 'ambiguous_label_branch'
            else:
                choices, reason = [], 'no_label_branch'
        else:
            fractions = np.asarray(spec.get('fractions',[.5]))
            outlet = anchor == 'flow_outlet_branch'
            flow_endpoint = outlet or anchor == 'flow_inlet_branch'
            endpoint_selection = 'outlet_selection' if outlet else 'inlet_selection'
            directed = flow_endpoint or spec['position'] in {'before_end','after_start'} or bool(spec.get('fraction_reference')) or (
                not np.allclose(np.sort(fractions),np.sort(1-fractions),atol=.015,rtol=0))
            continuations, uncertain = defaultdict(set), defaultdict(set)
            label_degree = defaultdict(int)
            for index,row in enumerate(rows):
                for node in row['nodes']:
                    label_degree[node] += 1
                if row['flow_sign'] in (-1,1):
                    flow_start = int(row['flow_sign'] == -1)
                    continuation = flow_start if outlet else 1 - flow_start
                    continuations[row['nodes'][continuation]].add(index)
                else:
                    for node in row['nodes']:
                        uncertain[node].add(index)
            choices = []
            for index,row in enumerate(rows):
                if directed and row['flow_sign'] not in (-1,1) and spec.get("flow_direction_fallback") != "midpoint":
                    continue
                reverse = row['flow_sign']==-1
                flow_start = int(reverse)
                endpoint = row['nodes'][1 - flow_start if outlet else flow_start]
                if flow_endpoint and (continuations[endpoint] or uncertain[endpoint] - {index}):
                    continue
                if (spec.get(endpoint_selection) in {'terminal', 'lowest_z', 'highest_fh', 'leftmost', 'rightmost', 'anterior'} or
                        (name == 'ACA' and anchor == 'flow_inlet_branch')):
                    # Other labels at a junction do not extend this label.
                    if label_degree[endpoint] != 1:
                        continue
                    if endpoint not in self.context.graph:
                        # A real label transition may lie inside a graph path.
                        # Background gaps do not create new physical entries.
                        from .planes import _sample_path_labels
                        side = 1 - flow_start if outlet else flow_start
                        sample = row['span']['sample_end' if side else 'sample_start'] + (1 if side else -1)
                        points = self.context.paths[row['path_index']]
                        if self.context.trunk_segmentation is None or not 0 <= sample < len(points):
                            continue
                        neighbour = int(_sample_path_labels(points[sample:sample+1],
                            self.context.trunk_segmentation, self.context.trunk_spacing,
                            self.context.trunk_origin)[0])
                        if neighbour <= 0 or neighbour == value:
                            continue
                choices.append(self.selection(row,reverse=reverse))
            missing = ('flow_direction_unavailable' if directed and not any(row['flow_sign'] in (-1,1) for row in rows) else
                f'{anchor}_not_found' if flow_endpoint else 'no_label_branch')
            if spec.get('scope','label')=='component':
                by_component = defaultdict(list)
                for selection in choices:
                    index = selection['branch_path_index']
                    by_component[self.context.components[self.context.edges[index][0]]].append(selection)
                chosen,reasons = [],[]
                for options in by_component.values():
                    kept,why = self.choose(options,spec,missing)
                    chosen.extend(kept)
                    if why:
                        reasons.append(why)
                choices,reason = chosen,reasons[0] if reasons else '' if chosen else missing
            else:
                choices,reason = self.choose(choices,spec,missing)
        if (not choices and spec.get('connection_fallback') == 'flow_endpoint' and reason in {
                'portal_confluence_not_found', 'pv_first_split_not_found',
                'portal_inlet_not_found', 'label_reference_not_found', 'label_reference_too_short',
                'mca_exit_not_found', 'ba_root_not_found', 'ba_pca_entry_unreachable'}):
            choices, reason = self.flow_endpoint_fallback(name, value, spec, reason)
        for selection in choices:
            for field in ('inlet_selection', 'outlet_selection'):
                if field in spec:
                    selection[f'branch_{field}'] = spec[field]
            selection.update(selection_source='single_label_branch',
                path_selection=selection.get('path_selection', spec.get('path_selection','unique')),
                branch_selection_anchor=selection.get('branch_selection_anchor',anchor),selection_scope=spec.get('scope','label'),connection_fallback=bool(selection.get('connection_fallback')))
        self.audit.append(dict(reason=reason,selected_count=len(choices)))
        return choices,reason
