"""Compare the physical centerlines occupied by planes between QC runs."""
import base64
import gzip
import json
from pathlib import Path

import numpy as np

_CASE_DATA = b'<script id="caseData" type="application/octet-stream">'
_END_SCRIPT = b"</script>"
_TOLERANCE_MM = .05


def _case_paths(report):
    """Read the navigation payload without loading the report's media."""
    with report.open("rb") as handle:
        pending = b""
        while _CASE_DATA not in pending:
            chunk = handle.read(65536)
            if not chunk:
                raise ValueError(f"Missing case data in {report}")
            pending = pending[-len(_CASE_DATA):] + chunk
        pending = pending.split(_CASE_DATA, 1)[1]
        pieces = []
        while _END_SCRIPT not in pending:
            pieces.append(pending[:-len(_END_SCRIPT)])
            chunk = handle.read(65536)
            if not chunk:
                raise ValueError(f"Truncated case data in {report}")
            pending = pending[-len(_END_SCRIPT):] + chunk
        pieces.append(pending.split(_END_SCRIPT, 1)[0])
    data = json.loads(gzip.decompress(base64.b64decode(b"".join(pieces))))
    # Prefer the extracted line. Smoothing is a display and sampling step.
    return {int(row["id"]): row["points"]
            for key in ("paths", "extractedPaths") for row in data.get(key, [])}


def read_plane_paths(report):
    """Return target-label to occupied-path geometry, or None without evidence."""
    try:
        report = Path(report)
        planes = json.loads(report.with_name("planes.json").read_text(encoding="utf-8"))
        paths = _case_paths(report) if planes else {}
        grouped = {}
        for plane in planes:
            label = plane.get("label_name") or plane.get("segmentation_label") or plane["name"]
            index = int(plane["path_index"])
            points = np.asarray(paths[index], dtype=float)
            if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
                return None
            grouped.setdefault(str(label), {})[index] = points
        return {label: list(occupied.values()) for label, occupied in grouped.items()}
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return None


def _covers(reference, observed, squared_tolerance):
    first, second = reference[:-1], reference[1:]
    segment = second - first
    norm = np.einsum("ij,ij->i", segment, segment)
    delta = observed[:, None] - first
    dot = np.einsum("ijk,jk->ij", delta, segment)
    fraction = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0).clip(0, 1)
    error = delta - fraction[..., None] * segment
    return bool(np.all(np.min(np.einsum("ijk,ijk->ij", error, error), axis=1) <= squared_tolerance))


def _same_path(before, after):
    if np.array_equal(before, after) or np.array_equal(before, after[::-1]):
        return True
    tolerance = _TOLERANCE_MM
    for ends in (after[[0, -1]], after[[-1, 0]]):
        if np.max(np.linalg.norm(before[[0, -1]] - ends, axis=1)) <= tolerance:
            squared = tolerance * tolerance
            return _covers(before, after, squared) and _covers(after, before, squared)
    return False


def compare_plane_paths(before, after):
    """Compare occupied paths per vessel, independent of path index and plane count."""
    if before is None or after is None:
        return {"changed": None, "labels": []}
    changed = []
    for label in sorted(before.keys() | after.keys()):
        old, new = before.get(label, []), after.get(label, [])
        matches = [[_same_path(a, b) for b in new] for a in old]
        # Membership of each distinct occupied path is what changes the review.
        if any(not any(row) for row in matches) or any(
            not any(row[j] for row in matches) for j in range(len(new))
        ):
            changed.append(label)
    return {"changed": bool(changed), "labels": changed}


def add_plane_path_comparison(result, before):
    report = result.get("summary", {}).get("analysis_report_file")
    if before is not None and report:
        result["plane_path_change"] = compare_plane_paths(before, read_plane_paths(report))
