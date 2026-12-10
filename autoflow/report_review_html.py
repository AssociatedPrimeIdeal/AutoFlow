"""Assemble the same offline QC document for desktop, CLI and Python exports."""

import base64
from functools import lru_cache
from html import escape
import json
from pathlib import Path
import re
import struct

from .report_brand import penguin_uri
from .report_review_evidence import encode_json


_GROUPS = {
    "aorta_systemic_branches": ("A", "Aorta & systemic branches"),
    "pulmonary_arteries": ("P", "Pulmonary arteries"),
    "portal_splenic_venous": ("V", "Portal & splenic veins"),
}
_COLORS = ("#81c8ff", "#5de2b4", "#d2a1ff", "#f6d478", "#e7a384", "#9ab6b8")
_MEASUREMENTS = (
    ("Flow", "mL/s", "q"), ("Area", "mm²", "area"), ("Mean velocity", "cm/s", "meanVelocity"),
    ("Peak velocity", "cm/s", "peakVelocity"), ("Mean WSS", "Pa", "wss_wall_mean_Pa_t"),
    ("Peak WSS", "Pa", "wss_wall_peak_Pa_t"), ("Mean TKE", "J/m³", "tke_mean_J_m3_t"),
    ("Peak TKE", "J/m³", "tke_peak_J_m3_t"), ("Relative pressure", "Pa", "relative_pressure_mean_Pa_t"),
    ("Pressure gradient", "Pa/m", "pressure_gradient_mag_mean_Pa_m_t"),
)


@lru_cache(maxsize=2)
def _asset(name):
    return (Path(__file__).with_name("report_assets") / name).read_text(encoding="utf-8")


def _group_order(graphs, steps):
    """Merge native graph orders, inserting optional stages at their actual position."""
    order = []
    for names in ([*group.get("stages", {})] for group in graphs.values()):
        for i, name in enumerate(names):
            if name in order:
                continue
            anchor = next((later for later in names[i + 1:] if later in order), None)
            if anchor is None:
                order.append(name)
            else:
                order.insert(order.index(anchor), name)
    for step in steps:
        if step["name"] not in order and step.get("records"):
            order.append(step["name"])
    return order


def _stage_data(snapshot, model, sections):
    graphs = snapshot.get("graph_review_outputs", {}) if "images" in sections else {}
    steps = snapshot.get("processing_steps", []) if "qc" in sections else []
    records = {step["name"]: [dict(row) for row in step.get("records", [])] for step in steps}
    missing = {step["name"]: step.get("missing", []) for step in steps}
    checks = {check["id"]: check for check in model["checks"]}
    marker_codes = {}
    for marker in model["spatial"]["markers"] if "qc" in sections and "images" in sections else []:
        if marker["locationMethod"] != "flow_segment_midpoint" or marker["status"] not in {"warning", "error"}:
            continue
        check = next((checks[key] for key in marker["issueIds"] if key in checks), {})
        parts = check.get("title", "").split(" · ")
        group = parts[1] if len(parts) > 2 else ""
        row = {"id": marker["id"], "group": group, "action": "retained", "reason": marker["summary"],
               "points": [marker["point"]], "issueIds": marker["issueIds"]}
        records.setdefault("Flow-C filtering", []).append(row)
    groups, node_ids = [], {}
    all_groups = dict.fromkeys([*graphs, *(row["group"] for rows in records.values() for row in rows)])
    for i, key in enumerate(all_groups):
        prefix, name = _GROUPS.get(key, (f"G{i + 1}", key.replace("_", " ").capitalize() or "Unassigned"))
        native = graphs.get(key, {})
        geometry = native.get("geometry", [])
        stages = native.get("stages", {})
        nodes = {}
        for raw in geometry.values() if isinstance(geometry, dict) else geometry:
            for node in struct.iter_unpack("<fff", base64.b64decode(raw["points"])):
                location = tuple(round(value, 3) for value in node)
                if location not in nodes:
                    nodes[location] = f"{prefix}-N{len(nodes) + 1:03}"
        node_ids[key] = nodes
        groups.append({"key": key, "name": name, "prefix": prefix, "color": _COLORS[i % len(_COLORS)],
                       "stages": stages, "geometry": geometry})
    lookup = {group["key"]: group for group in groups}
    order = _group_order(graphs, [{"name": name, "records": rows} for name, rows in records.items()])
    counters = dict.fromkeys(all_groups, 0)
    for name in order:
        for row in records.get(name, []):
            key = row["group"]
            group = lookup[key]
            counters[key] += 1
            points = row.get("points") or []
            row["code"] = f"{group['prefix']}-{'E' if len(points) == 2 else 'S'}{counters[key]:03}"
            row["groupName"] = group["name"]
            anchors = {}
            for point in points[:1] + points[-1:]:
                label = node_ids[key].get(tuple(round(value, 3) for value in point))
                if label:
                    anchors[label] = point
            row["nodes"] = list(anchors)
            row["nodeAnchors"] = list(anchors.items())
            for issue in row.pop("issueIds", []):
                marker_codes[issue] = row["code"]
    return groups, order, records, missing, marker_codes


def _issues(model, marker_codes):
    planes = {plane["id"]: plane for plane in model["planes"]}
    rows = []
    for group in model["groups"]:
        status = group["status"]
        stale = group["validity"] == "stale" and group["required"]
        if status not in {"warning", "error"} and not stale:
            continue
        link = {}
        stage = group["stage"].lower()
        title = group["title"].lower()
        code = next((marker_codes[key] for key in group["sourceIssueIds"] if key in marker_codes), None)
        if code:
            link = {"stage": "Flow-C filtering", "record": code}
        else:
            plane = next((planes[key] for key in group["planeIds"] if key in planes), None)
            if plane:
                link = {"plane": plane["index"], "phase": next(iter(group["phaseIndices"]), 0)}
            elif "segmentation" in stage:
                link = {"stage": "Mask cleanup"}
            elif "placement" in title or "plane selection" in title:
                link = {"stage": "Plane Placement"}
            elif "centerline" in stage:
                link = {"stage": "Final centerlines"}
            elif "correction" in title:
                link = {"stage": "Segment & BGC"}
        rows.append({"status": group["statusLabel"], "kind": status, "title": group["title"],
                     "summary": group["summary"], "action": group["action"], "link": link})
    rank = {"error": 0, "warning": 1, "unavailable": 2}
    return sorted(rows, key=lambda row: rank[row["kind"]])


def _surface(spatial):
    vertices, triangles, labels = [], [], []
    for part in spatial["surfaces"]:
        offset = len(vertices)
        vertices.extend(part["vertices"])
        triangles.extend([v + offset for v in face] for face in part["triangles"])
        labels.extend(part["faceLabels"] or [part["labelId"]] * len(part["triangles"]))
    return [vertices, triangles, labels]


def _plane(plane, metric_keys):
    metric = plane["reviewMetric"]
    series = {**plane["series"], **plane["extras"]}
    slices = [None if not row else {
        "source": row.get("source", "Cut plane"), "windowed": bool(row.get("windowed")),
        "size": row["size"], "fov": row["fov_mm"], "graySize": row["size"],
        "g": row.get("gray"), "m": row["mask"],
    } for row in plane["reviewSlices"]]
    label_name = re.sub(r" \[ID \d+\]$", "", plane["labelName"])
    name = plane["name"] or label_name
    return {"id": plane["id"], "index": plane["index"], "name": name,
            "p": plane["center"], "normal": plane["normal"], "pathId": plane["pathId"], "labelId": plane["labelId"],
            "series": [series.get(key) or [] for key in metric_keys], "slices": slices,
            "summary": [plane["summary"]["cycleVolume"], metric.get("netflow_forward_mL_beat"),
                        metric.get("netflow_reverse_mL_beat")],
            "wssWallCounts": metric.get("wss_wall_valid_sample_count_t") or [],
            "signedCycleVolume": plane["summary"]["cycleVolumeSigned"],
            "validity": plane["stateLabel"], "placement": plane["placement"]}


def _pattern_script(identifier, content, mime="application/octet-stream"):
    return f'<script id="{identifier}" type="{mime}">{content}</script>'


def render_review_document(snapshot, model, sections, evidence):
    spatial = model["spatial"]
    groups, order, decisions, missing, marker_codes = _stage_data(snapshot, model, sections)
    spatial_on = "images" in sections
    metrics = [row for row in _MEASUREMENTS if row[2] in {"q", "area", "meanVelocity", "peakVelocity"}
               or any(row[2] in plane["extras"] for plane in model["planes"])]
    planes = [_plane(plane, [row[2] for row in metrics]) for plane in model["planes"]]
    for plane in planes:
        if not spatial_on:
            plane["slices"] = []
            plane["p"] = plane["normal"] = None
        if not {"metrics", "curves"} & sections:
            plane["wssWallCounts"] = []
            plane["series"] = [[] for _ in metrics]
            plane["summary"] = []
    assets = snapshot.get("review_assets", {}) if spatial_on else {}
    meta = assets.get("meta", {})
    pcmra = meta.get("prep", {}).get("pcmra", {})
    bounds = spatial["bounds"] if spatial_on else None
    if not bounds and pcmra.get("shape"):
        bounds = [[0, 0, 0], [(n - 1) * step for n, step in zip(pcmra["shape"], pcmra["resolution"])]]
    scene = spatial_on and (spatial["available"] or any(plane["p"] and plane["normal"] for plane in planes)
                            or any(layer.get("available") for layer in meta.values()))
    status = snapshot.get("metric_output_status", {})
    packed = {"phaseCount": max(1, model["phaseCount"]), "rr": model["rrMs"], "planes": planes,
              "bounds": bounds or [[0, 0, 0], [1, 1, 1]],
              "paths": spatial["paths"] if spatial_on else [],
              "extractedPaths": snapshot.get("extracted_paths", []) if spatial_on else [],
              "planeRules": snapshot.get("plane_rule_outcomes", []) if "qc" in sections else [],
              "labelNames": {row["id"]: row["name"] for row in model["labelDefinitions"]},
              "surface": _surface(spatial) if spatial_on else [[], [], []],
              "boundary": spatial["segmentation"]["points"] if spatial_on else [],
              "skeleton": spatial["skeleton"] if spatial_on else [],
              "groups": groups, "order": order, "decisions": decisions, "missing": missing,
              "issues": _issues(model, marker_codes), "status": status, "metrics": [row[:2] for row in metrics],
              "correction": snapshot.get("source_metadata", {}).get("background_phase_correction", {}),
              "segmentation": snapshot.get("segmentation_source", ""),
              "spatial": scene, "includeMetrics": "metrics" in sections,
              "includeCurves": "curves" in sections}
    template = _asset("review.html")
    values = {
        "{{CASE_TITLE}}": escape(model["title"]),
        "{{CASE_META}}": escape(f'{model["phaseCount"]} acquired phases · {len(planes)} planes'),
        "{{SOURCE_EVIDENCE}}": evidence,
        "{{PENGUIN_URI}}": penguin_uri(),
    }
    template = re.sub(r"\{\{(?:CASE_TITLE|CASE_META|SOURCE_EVIDENCE|PENGUIN_URI)\}\}", lambda match: values[match[0]], template)
    resources = assets.get("resources", {})
    script = [_pattern_script("caseData", encode_json(packed)),
              _pattern_script("resources", json.dumps(meta).replace("<", "\\u003c"),
                              "application/json")]
    audit = snapshot.get("processing_audit") if {"qc", "images"} <= set(sections) else None
    if audit:
        script.append(_pattern_script("processingAudit", encode_json(audit)))
    for key, value in resources.items():
        if re.fullmatch(r"(?:wss|stream|path|tke|corr)Frame\d+|maskFrames", key):
            script.append(_pattern_script(key, value))
    return template + "".join(script) + "<script>\n" + _asset("review.js") + "\n</script></body></html>"
