"""Resolve the proximal PCA segment immediately downstream of an inlet."""

from math import dist

from .ba_pca import _select_medial_entry, enumerate_ba_entries


def _pca_entries(branches, name, value, spec):
    entries, _ = enumerate_ba_entries(branches, value)
    yield "ba_route", entries
    parents = ("LICA", "LCarotid") if name == "LPCA" else ("RICA",)
    entries, _ = branches.references(name, value, dict(
        spec, anchor="label_reference_branch", path_selection="all",
        reference_labels=parents, _topological_only=True,
    ))
    yield "ipsilateral_ica", entries
    yield "flow_inlet", branches._flow_endpoint_choices(branches.rows(value), True, {})


def _headward_alignment(candidate):
    start = candidate["branch_start_point_mm"]
    end = candidate["branch_end_point_mm"]
    chord_mm = dist(start, end)
    return round((end[2] - start[2]) / chord_mm, 6) if chord_mm else -1.


def _entry_key(candidate):
    path = candidate.get("branch_inlet_stem_path_index", candidate["branch_path_index"])
    point = candidate.get("branch_entry_point_mm", candidate["branch_start_point_mm"])
    return path, tuple(point)


def continuous_pca_inlet(branches, name, value, spec, is_supported):
    rows = branches.rows(value)
    for source, entries in _pca_entries(branches, name, value, spec):
        candidates = [local for entry in entries for local in branches._local_inlet_candidates(entry, rows)
                      if is_supported is None or is_supported(local)]
        if not candidates:
            continue
        entries_by_candidate = [_entry_key(candidate) for candidate in candidates]
        if len(set(entries_by_candidate)) > 1:
            anterior_coordinates = [round(point[1], 5) for _, point in entries_by_candidate]
            most_anterior = min(anterior_coordinates)
            branches.audit.append(dict(pca_anterior_candidates=[
                dict(path_index=candidate["branch_path_index"], inlet_ap_mm=coordinate)
                for candidate, coordinate in zip(candidates, anterior_coordinates)]))
            candidates = [candidate for candidate, coordinate in zip(candidates, anterior_coordinates)
                          if coordinate == most_anterior]
        if len(candidates) > 1:
            alignments = [_headward_alignment(candidate) for candidate in candidates]
            branches.audit.append(dict(pca_headward_candidates=[
                dict(path_index=candidate["branch_path_index"], headward_alignment=alignment)
                for candidate, alignment in zip(candidates, alignments)]))
            best = max(alignments)
            candidates = [candidate for candidate, alignment in zip(candidates, alignments) if alignment == best]
        selected, reason = _select_medial_entry(branches, name, candidates, source, "",
                                               independent=source == "flow_inlet")
        if not selected:
            stems = {candidate.get("branch_inlet_stem_path_index") for candidate in candidates}
            if len(stems) == 1 and None not in stems:
                reason = "ambiguous_pca_local_outlet"
        return selected, reason
    return [], "no_supported_pca_route"
