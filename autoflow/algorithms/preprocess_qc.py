"""Label-preserving provenance for temporal voting and skeleton preprocessing."""

import numpy as np
from scipy.ndimage import find_objects


def _fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def build_segmentation_preprocess_qc(raw, vote_input, voted, retained, processed,
                                    *, resolution, label_map=None, label_groups=None,
                                    group_specs=(), processed_groups=None, temporal_group_mask=None,
                                    morphology_groups=None):
    """Compare spatial support, keeping phase and union denominators explicit.

    Voting is the existing per-voxel mode, including background and breaking
    ties by the smallest numeric label. Source phase labels remain unchanged;
    downstream temporal masks additionally depend on group availability and
    per-phase component filtering.
    """
    raw = np.asarray(raw)
    source = np.asarray(vote_input)
    same_input = raw is source
    if raw.ndim == 3:
        raw = raw[..., None]
    if same_input:
        source = raw
    elif source.ndim == 3:
        source = source[..., None]
    voted, retained = np.asarray(voted), np.asarray(retained)
    processed = np.asarray(processed, dtype=bool)
    names = {int(value): str(name) for name, value in dict(label_map or {}).items()}
    groups = {}
    for name, config in dict(label_groups or {}).items():
        for value in config.get("labels", []):
            groups.setdefault(int(value), []).append(str(name))
    for spec in group_specs:
        for value in spec["labels"]:
            groups[int(value)] = [str(spec["name"])]

    def destinations(winners, denominator):
        values, counts = np.unique(winners, return_counts=True)
        return [{"label": int(value), "label_name": names.get(int(value), "background" if int(value) == 0 else f"label_{value}"),
                 "voxel_count": int(count), "fraction": _fraction(int(count), denominator)}
                for value, count in zip(values, counts)]

    records = []
    boxed = _label_support_boxes(raw, source, voted, retained)
    if boxed is None:
        values = sorted(set(int(value) for value in np.unique(raw) if int(value) > 0)
                        | set(int(value) for value in np.unique(source) if int(value) > 0))
        boxes = None
    else:
        values, boxes = boxed
    for value in values:
        if boxes is None:
            raw_presence = raw == value
            presence = raw_presence if same_input else source == value
            support = np.any(raw_presence, axis=3) | np.any(presence, axis=3)
            support |= (voted == value) | (retained == value)
            region = find_objects(support, max_label=1)[0]
            raw_presence = raw_presence[region]
            presence = raw_presence if same_input else presence[region]
        else:
            region = boxes[value]
            raw_presence = raw[region] == value
            presence = raw_presence if same_input else source[region] == value
        voted_local, retained_local = voted[region], retained[region]
        # Phase statistics only need voxels where this label appears in any
        # input phase, in the vote, or in the retained groups.
        union = np.any(presence, axis=3)
        raw_union = union if same_input else np.any(raw_presence, axis=3)
        active = union | raw_union | (voted_local == value) | (retained_local == value)
        raw_presence = raw_presence[active]
        presence = raw_presence if same_input else presence[active]
        union = union[active]
        raw_union_count = int(np.count_nonzero(raw_union))
        union_count = int(np.count_nonzero(union))
        raw_counts = np.count_nonzero(raw_presence, axis=0)
        counts = raw_counts if same_input else np.count_nonzero(presence, axis=0)
        voted_local, retained_local = voted_local[active], retained_local[active]
        winner, kept = voted_local == value, retained_local == value
        processed_for_label = processed[region][active]
        if processed_groups is not None and groups.get(value):
            processed_for_label = np.zeros(voted_local.shape, dtype=bool)
            for group in groups[value]:
                if group in processed_groups:
                    processed_for_label |= np.asarray(processed_groups[group], dtype=bool)[region][active]
        voted_count, kept_count = int(np.count_nonzero(winner)), int(np.count_nonzero(kept))
        union_lost = union & ~winner
        lost_count = int(np.count_nonzero(union_lost))
        component_removed = int(np.count_nonzero(winner & ~kept))
        morphology_removed = int(np.count_nonzero(kept & ~processed_for_label))
        morphology_for_label = None
        if morphology_groups is not None:
            morphology_for_label = np.zeros(voted_local.shape, dtype=bool)
            for group in groups.get(value, []):
                if group in morphology_groups:
                    morphology_for_label |= np.asarray(morphology_groups[group], dtype=bool)[region][active]
            component_removed = int(np.count_nonzero(winner & morphology_for_label & ~processed_for_label))
            morphology_removed = int(np.count_nonzero(winner & ~morphology_for_label))
        component_input = voted_count if morphology_for_label is None else int(np.count_nonzero(winner & morphology_for_label))
        morphology_input = kept_count if morphology_for_label is None else voted_count
        temporal_local = None if temporal_group_mask is None else np.asarray(temporal_group_mask)[region][active]
        phases = []
        for phase_index in range(source.shape[3]):
            current = presence[..., phase_index]
            original_count, count = int(raw_counts[phase_index]), int(counts[phase_index])
            overlap = int(np.count_nonzero(current & winner))
            removed = count - overlap
            cleanup_removed = 0 if same_input else original_count - int(np.count_nonzero(raw_presence[..., phase_index] & current))
            loss = current & ~winner
            background = int(np.count_nonzero(loss & (voted_local == 0)))
            phase_component_removed = int(np.count_nonzero(current & winner & ~kept))
            phase_component_input = overlap
            if morphology_for_label is not None:
                phase_component_input = int(np.count_nonzero(current & winner & morphology_for_label))
                phase_component_removed = int(np.count_nonzero(current & winner & morphology_for_label & ~processed_for_label))
            temporal_kept = None if temporal_local is None else int(np.count_nonzero(
                current & temporal_local[:, min(phase_index, temporal_local.shape[1] - 1)]
            ))
            phases.append({
                "phase_index": int(phase_index),
                "input_voxels": original_count, "vote_input_voxels": count,
                "cleanup_removed_voxels": cleanup_removed,
                "cleanup_removed_fraction": _fraction(cleanup_removed, original_count),
                "vote_overlap_voxels": overlap, "vote_removed_voxels": removed,
                "vote_removed_fraction": _fraction(removed, count),
                "vote_added_voxels": voted_count - overlap,
                "vote_removed_to_background_voxels": background,
                "vote_removed_to_other_labels_voxels": removed - background,
                "vote_destinations": destinations(voted_local[loss], count),
                "component_removed_voxels": phase_component_removed,
                "component_removed_fraction": _fraction(phase_component_removed, phase_component_input),
                "retained_overlap_voxels": int(np.count_nonzero(current & kept)),
                "temporal_group_retained_voxels": temporal_kept,
                "temporal_group_removed_voxels": None if temporal_kept is None else count - temporal_kept,
                "temporal_group_removed_fraction": None if temporal_kept is None else _fraction(count - temporal_kept, count),
            })
        if not union_count:
            status = "removed_by_4d_cleanup"
        elif not voted_count:
            status = "removed_by_majority_vote"
        elif morphology_for_label is not None and not component_input:
            status = "removed_by_skeleton_preprocessing"
        elif not kept_count:
            status = "removed_by_group_component_filter"
        elif not np.any(kept & processed_for_label):
            status = "removed_by_skeleton_preprocessing"
        elif lost_count or component_removed or morphology_removed or np.any(raw_counts != counts):
            status = "partial_loss"
        else:
            status = "retained"
        records.append({
            "label": value, "label_name": names.get(value, f"label_{value}"),
            "group_names": groups.get(value, []), "status": status,
            "input_union_voxels": raw_union_count, "vote_input_union_voxels": union_count,
            "voted_voxels": voted_count, "retained_group_voxels": kept_count,
            "skeleton_input_voxels": int(np.count_nonzero(kept & processed_for_label)),
            "vote_removed_union_voxels": lost_count,
            "vote_removed_union_fraction": _fraction(lost_count, union_count),
            "vote_destinations": destinations(voted_local[union_lost], union_count),
            "component_removed_voxels": component_removed,
            "component_removed_fraction": _fraction(component_removed, component_input),
            "morphology_removed_voxels": morphology_removed,
            "morphology_removed_fraction": _fraction(morphology_removed, morphology_input),
            "phases": phases,
        })
    return {
        "schema": "autoflow.segmentation_preprocess_qc.v1",
        "spatial_shape": list(voted.shape), "phase_count": int(source.shape[3]),
        "voxel_volume_mm3": float(np.prod(np.asarray(resolution, dtype=float))),
        "voting": {"method": "per_voxel_most_frequent_label", "background_included": True,
                   "tie_break": "lowest_numeric_label", "affects": "3d_topology_and_group_label_availability",
                   "source_4d_labels_unchanged": True},
        "denominators": {
            "vote_removed_union_fraction": "spatial union of this label in the voting input",
            "phase_vote_removed_fraction": "this label in this phase of the voting input",
            "phase_cleanup_removed_fraction": "this label in this phase before 4D cleanup",
            "component_removed_fraction": "this label after morphology" if morphology_groups is not None else "this label in the voted 3D volume",
            "phase_component_removed_fraction": "this phase's label voxels that survived voting and morphology" if morphology_groups is not None else "this phase's label voxels that survived voting",
            "morphology_removed_fraction": "this label in the voted 3D volume" if morphology_groups is not None else "this label after merged-group component filtering",
            "phase_temporal_group_removed_fraction": "this phase's label in the voting input, compared with the downstream temporal group mask",
        },
        "labels": records,
    }


def _label_support_boxes(raw, source, voted, retained):
    """Find each positive label's exact support with a fixed number of scans."""
    arrays = (raw, source, voted, retained)
    if any(array.dtype.kind not in "iub" for array in arrays):
        return None
    largest = int(raw.max(initial=0))
    if raw is not source:
        largest = max(largest, int(source.max(initial=0)))
    if largest > 4096:
        return None
    if largest <= 0:
        return [], {}
    raw_boxes = find_objects(raw, max_label=largest)
    source_boxes = raw_boxes if source is raw else find_objects(source, max_label=largest)
    voted_boxes = find_objects(voted, max_label=largest)
    retained_boxes = find_objects(retained, max_label=largest)
    values, boxes = [], {}
    for index in range(largest):
        if raw_boxes[index] is None and source_boxes[index] is None:
            continue
        regions = [region[:3] for region in (
            raw_boxes[index], source_boxes[index], voted_boxes[index], retained_boxes[index]
        ) if region is not None]
        value = index + 1
        values.append(value)
        boxes[value] = tuple(
            slice(min(region[axis].start for region in regions),
                  max(region[axis].stop for region in regions))
            for axis in range(3)
        )
    return values, boxes
