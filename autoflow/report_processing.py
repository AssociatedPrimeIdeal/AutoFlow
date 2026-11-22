"""Path-level decisions exported from the recorded graph cleanup audit."""

from .quality_cycles import RETENTION_REASONS


_FLOW_REASONS = {
    **RETENTION_REASONS,
    "flow_C_below_threshold": "Flow-C was below the cutoff and the path passed the deletion checks.",
    "path_resegmented": "A previous deletion changed the graph and this chain was replaced by a new chain.",
}


def _decision(group, record, index, *, action=None, reason=None, threshold=None, closed=False):
    points = record.get("points_mm") or []
    if len(points) < 2:
        return None
    indices = record.get("input_node_indices")
    point_count = len(set(indices)) if indices else len({tuple(point) for point in points})
    if closed and points[0] != points[-1]:
        points = [*points, points[0]]
    span_labels = record.get("source_labels") or record.get("node_labels") or []
    return {
        "id": record.get("audit_id") or str(index + 1),
        "auditId": record.get("audit_id"),
        "group": group["group_name"],
        "action": action or record.get("decision", "retained"),
        "reason": reason or str(record.get("reason", "")).replace("_", " "),
        "points": points,
        "pointCount": point_count,
        "edgeCount": len(points) - 1,
        "score": record.get("flow_C", record.get("direction_confidence")),
        "signedConfidence": record.get("direction_confidence") if "flow_C" in record else None,
        "threshold": record.get("flow_threshold", threshold),
        "evaluatedPass": record.get("evaluation_pass"),
        "decisionPass": record.get("removal_pass", record.get("superseded_pass")),
        "labels": [group["labels"].get(label, str(label)) for label in span_labels if label > 0],
    }


def build_processing_audit(groups):
    """Use decision-stage geometry and archived scores without rescoring final paths."""
    output = {}
    for group in groups:
        label_names = {
            row["label"]: row["label_name"]
            for path in group.get("paths", [])
            for row in path.get("labels", [])
            if isinstance(row, dict) and "label" in row and "label_name" in row
        }
        source = {"group_name": group["group_name"], "labels": label_names}
        cleanup = group.get("cycle_cleanup") or {}
        if not cleanup:
            continue
        removed = cleanup.get("removed_paths") or []
        evaluations = cleanup.get("path_evaluations") or []
        threshold = cleanup.get("flow_threshold")
        flow_rows = output.setdefault("Flow-C filtering", [])
        for index, record in enumerate(removed):
            row = _decision(source, record, index, action="removed",
                            reason=_FLOW_REASONS.get(record.get("reason")), threshold=threshold)
            if row:
                flow_rows.append(row)
        other = [record for record in evaluations if record.get("decision") in {"retained", "rejected", "superseded"}]
        if not evaluations:
            other = cleanup.get("rejected_paths") or []
        for index, record in enumerate([*other, *(cleanup.get("protected_edges") or [])]):
            action = "resegmented" if record.get("decision") == "superseded" else "retained"
            row = _decision(source, record, index, action=action,
                            reason=_FLOW_REASONS.get(record.get("reason")), threshold=threshold)
            if row:
                flow_rows.append(row)

        clip = cleanup.get("mask_clip") or {}
        for index, record in enumerate(clip.get("records") or []):
            if record.get("decision") != "retained":
                continue
            row = _decision(source, record, index,
                            reason="This outside-mask interval connects two mask-supported parts of the graph.")
            if row:
                output.setdefault("Mask clipping", []).append(row)

        opening = cleanup.get("lumen_cycle_opening") or {}
        for index, record in enumerate(opening.get("decisions") or []):
            if record.get("decision") != "retained":
                continue
            row = _decision(source, record, index, closed=True,
                            reason="The cycle did not reach the minimum in-mask area for opening.")
            if row:
                row.update(areaFraction=record.get("inside_area_fraction"),
                           areaThreshold=opening.get("min_area_fraction"))
                output.setdefault("Loop opening", []).append(row)
    return {stage: rows for stage, rows in output.items() if rows}
