"""Resolve configured vessel-group mergers from observed label contacts."""

import copy
import itertools

import numpy as np


def _contact_samples(labels, pairs, connectivity, mask=None):
    """Yield existing voxel-neighbour interfaces, never proximity bridges."""
    pairs = sorted({tuple(sorted(map(int, pair))) for pair in pairs})
    if not pairs:
        return
    labels = np.asarray(labels)
    values = np.unique(pairs)
    count = len(values)
    codes = np.asarray([np.searchsorted(values, a) * count + np.searchsorted(values, b)
                        for a, b in pairs])
    support = np.isin(labels, values)
    if mask is not None:
        support &= np.asarray(mask, dtype=bool)
    points = np.argwhere(support)
    first = labels[tuple(points.T)]
    for offset in itertools.product((-1, 0, 1), repeat=3):
        if offset <= (0, 0, 0) or (connectivity == 6 and sum(map(abs, offset)) != 1):
            continue
        neighbors = points + offset
        inside = np.all((neighbors >= 0) & (neighbors < labels.shape), axis=1)
        source, target = points[inside], neighbors[inside]
        a, b = first[inside], labels[tuple(target.T)]
        eligible = (a != b) & np.isin(b, values)
        if mask is not None:
            eligible &= np.asarray(mask)[tuple(target.T)]
        source, target, a, b = source[eligible], target[eligible], a[eligible], b[eligible]
        actual = (np.searchsorted(values, np.minimum(a, b)) * count
                  + np.searchsorted(values, np.maximum(a, b)))
        selected = np.isin(actual, codes)
        if np.any(selected):
            yield source[selected], target[selected], np.column_stack((
                np.minimum(a[selected], b[selected]), np.maximum(a[selected], b[selected])))


def label_contact_counts(labels, pairs, connectivity=26):
    counts = {}
    for _, _, contacts in _contact_samples(labels, pairs, connectivity):
        values, frequencies = np.unique(contacts, axis=0, return_counts=True)
        for pair, frequency in zip(values, frequencies):
            key = tuple(map(int, pair))
            counts[key] = counts.get(key, 0) + int(frequency)
    return counts


def cut_label_pair_contacts(mask, labels, pairs, connectivity=26):
    """Cut forbidden interfaces on a topology copy; source labels stay intact."""
    result = np.asarray(mask, dtype=bool).copy()
    for source, target, _ in _contact_samples(labels, pairs, connectivity, mask):
        result[tuple(source.T)] = False
        result[tuple(target.T)] = False
    return result


def merge_groups_on_contacts(specs, configured, label_map, labels, params_for_group, *, independent_labels=()):
    """Join only groups with an observed configured label-pair interface."""
    parents = list(range(len(specs)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    owners = {name: index for index, spec in enumerate(specs) for name in spec['source_groups']}
    rules, evidence = [], []
    for name, config in configured.items():
        for target, raw_pairs in config.get('merge_contacts', {}).items():
            if name not in owners or target not in owners or owners[name] == owners[target]:
                continue
            left, right = owners[name], owners[target]
            pairs = []
            for raw_pair in raw_pairs:
                if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
                    raise ValueError('merge_contacts entries must be pairs of label names or IDs')
                try:
                    a, b = (int(label_map.get(value, value)) for value in raw_pair)
                except (TypeError, ValueError):
                    continue  # A custom/legacy label map may omit a named class.
                if a in independent_labels or b in independent_labels:
                    continue
                if ((a in specs[left]['labels'] and b in specs[right]['labels']) or
                        (b in specs[left]['labels'] and a in specs[right]['labels'])):
                    pairs.append(tuple(sorted((a, b))))
            rules.append((left, right, pairs))
            connectivity = params_for_group(specs[min(left, right)]['name']).graph_connectivity
            contacts = label_contact_counts(labels, pairs, connectivity)
            if contacts:
                a, b = sorted((root(left), root(right)))
                parents[b] = a
                evidence.extend({'groups': [name, target], 'labels': list(pair),
                                 'neighbor_count': count, 'connectivity': connectivity}
                                for pair, count in sorted(contacts.items()))
    result = []
    for index, spec in enumerate(specs):
        if root(index) != index:
            continue
        members = [i for i in range(len(specs)) if root(i) == index]
        merged = copy.deepcopy(spec)
        if len(members) > 1:
            allowed = {pair for a, b, pairs in rules if a in members and b in members for pair in pairs}
            blocked = {tuple(sorted((a, b))) for i, j in itertools.combinations(members, 2)
                       for a in specs[i]['labels'] for b in specs[j]['labels']} - allowed
            merged['labels'] = sorted({value for i in members for value in specs[i]['labels']})
            merged['source_groups'] = [name for i in members for name in specs[i]['source_groups']]
            merged['contact_merge'] = {
                'source_groups': copy.deepcopy([specs[i] for i in members]),
                'allowed_label_pairs': [list(pair) for pair in sorted(allowed)],
                'blocked_label_pairs': [list(pair) for pair in sorted(blocked)],
                'contacts': [row for row in evidence if all(name in merged['source_groups'] for name in row['groups'])],
            }
        result.append(merged)
    return result
