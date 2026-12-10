"""Default independent measurements and validation for label-specific planes."""

import copy
import math
import json
import os
import stat
from pathlib import Path
import tempfile


SMOOTHING_DEFAULTS = {
    'smoothing_method': 'radius_adaptive',
    'smoothing_radius_factor': 2.0,
    'smoothing_max_displacement_ratio': 0.15,
    'smoothing_sample_step_mm': 0.5,
    'smoothing_radius_sigma_mm': 3.0,
    'smoothing_backend': 'auto',
}


def smoothing_options(payload=None):
    """Validate the shared configuration used by GUI, API and plane builders."""
    payload = dict(payload or {})
    out = {key: payload.get(key, default) for key, default in SMOOTHING_DEFAULTS.items()}
    out['smoothing_method'] = str(out['smoothing_method']).lower()
    out['smoothing_backend'] = str(out['smoothing_backend']).lower()
    if out['smoothing_method'] not in {'radius_adaptive', 'savgol', 'none'}:
        raise ValueError('smoothing_method must be radius_adaptive, savgol or none')
    if out['smoothing_backend'] not in {'auto', 'cpu', 'gpu'}:
        raise ValueError('smoothing_backend must be auto, cpu or gpu')
    for key in ('smoothing_radius_factor', 'smoothing_sample_step_mm', 'smoothing_radius_sigma_mm',
                'smoothing_max_displacement_ratio'):
        out[key] = float(out[key])
        minimum = 0 if key in {'smoothing_radius_sigma_mm', 'smoothing_max_displacement_ratio'} else 1e-12
        if not math.isfinite(out[key]) or out[key] < minimum:
            raise ValueError(f'{key} must be finite and at least {minimum:g}')
    if out['smoothing_max_displacement_ratio'] > 1:
        raise ValueError('smoothing_max_displacement_ratio must be between 0 and 1')
    return out


def default_main_path(name):
    """Choose the root side of the label's own directed vessel tree."""
    return "outflow" if str(name) in {"SV", "SMV", "SSS", "StrS", "LTS", "RTS", "LIJV", "RIJV", "LVenousOutflow", "RVenousOutflow"} else "inflow"


LABEL_LAYOUT_DEFAULTS = {
    "plane_mode": "fixed_step", "cross_section_distance": 5.0,
    "start_distance": 0.0, "end_distance": 0.0, "anchor": "center",
    "anchor_offset_mm": 5.0, "direction": "both", "spacing_mode": "fraction",
    "segmentation_filter": None, "fov_boundary_filter": None,
    "fov_boundary_max_fraction": None, "smoothing_window": None,
    "smoothing_polyorder": None, "inter_time": None,
    **{key: None for key in SMOOTHING_DEFAULTS},
}


LANDMARK_ANCHORS = {
    "label_branch", "label_reference_branch", "flow_inlet_branch", "flow_outlet_branch", "portal_branch", "portal_common_trunk", "portal_inlet", "medial_ba_pca", "ba_pca_fork_entry", "ba_lpca_anterior_entry", "ba_pca_shortest_entry", "ba_pca_medial_entry", "pca_medial_inlet", "mca_ica_exit", "mpa_connected_trunk",
    "label_connections", "label_longest", "label_trunk", "label_reference", "straight_label_trunk",
    "label_level", "label_terminal", "pulmonary_split", "portal_confluence",
    "pv_first_split", "portal_trunk", "vertebral_confluence", "pca_split",
    "left_carotid_split", "right_carotid_split", "sinus_confluence",
    "aortic_origin", "arch_route", "continuous_pca_inlet", "continuous_mca_exit",
}


PCA_CONNECTION_ANCHORS = {"medial_ba_pca", "ba_pca_fork_entry", "ba_lpca_anterior_entry"}
FH_BRANCH_POLICIES = {"hf_longest", "longest_fh_span"}


def independent_pca_labels(rules, label_map):
    """Identify PCA labels whose active plan uses only the independent inlet anchor."""
    values = set()
    for name in ("LPCA", "RPCA"):
        rule = rules.get(name, {})
        placements = [*rule.get("placements", ()), *rule.get("when_labels_present", {}).get("placements", ())]
        if name in label_map and placements and all(p["anchor"] == "pca_medial_inlet" for p in placements):
            values.add(int(label_map[name]))
    return values


def supports_connection_flow_fallback(name, anchor):
    return (name == "PV" and anchor in {"portal_branch", "portal_common_trunk"}
            or name in {"SMV", "SV"} and anchor in {"label_reference_branch", "portal_inlet"}
            or name in {"LPA", "RPA", "BCT", "LCarotid", "LSA", "LRA", "RRA", "ACA"} and anchor == "label_reference_branch"
            or name == "MPA" and anchor == "mpa_connected_trunk"
            or name in {"LMCA", "RMCA"} and anchor in {"mca_ica_exit", "continuous_mca_exit"}
            or name in {"LPCA", "RPCA"} and anchor in PCA_CONNECTION_ANCHORS | {"ba_pca_shortest_entry", "ba_pca_medial_entry"})


def _aortic_branch_placements():
    return [{
        "anchor": "label_reference_branch", "reference_labels": ["AAO", "ARCH"],
        "connection_fallback": "flow_endpoint", "path_selection": "unique",
        "inlet_selection": "lowest_z", "position": "near", "offset_mm": 5.0,
    }]


def default_label_placements(name):
    """Positions on one graph branch, clipped to the target label."""
    def branch(fractions, *, inlet=None, selection="longest"):
        return [{"anchor":"flow_inlet_branch" if inlet else "label_branch", "scope":"label",
                 "path_selection":"unique" if inlet else selection,
                 "position":"fractions", "fractions":fractions, **({"inlet_selection":inlet} if inlet else {})}]
    def reference(*, fractions=None, offset=15., all_origins=False, selection="unique"):
        spec={"anchor":"label_reference_branch", "path_selection":"all" if all_origins else selection,
              "position":"fractions" if fractions is not None else "near"}
        spec.update(fractions=fractions) if fractions is not None else spec.update(offset_mm=offset)
        return [spec]
    if name in {"LVenousOutflow", "RVenousOutflow"}:
        return [{"anchor": "flow_outlet_branch", "scope": "label", "path_selection": "unique",
                 "position": "fractions", "fractions": [.4, .5], "fraction_reference": "flow_end",
                 "outlet_selection": "lowest_z"}]
    if name=='AAO':return branch([.3,.5,.7], selection="lowest_fh_endpoint")
    if name=='DAO':return branch([.1,.3,.5], inlet="highest_fh")
    if name in {'RICA','LCarotid'}:return branch([.4,.5],inlet="lowest_z")
    if name == 'LICA':return branch([.2,.4],inlet="lowest_z")
    if name in {'LVA','RVA'}:return branch([.4,.5],inlet="lowest_z")
    if name == 'BA':
        return [{"anchor": "label_branch", "scope": "label", "path_selection": "longest_fh_span",
                 "position": "after_start", "offset_mm": 8.0, "flow_direction_fallback": "midpoint"}]
    if name in {'LIJV','RIJV'}:return branch([.2,.4])
    if name in {'LRA','RRA'}:return [dict(reference(fractions=[.2,.3,.4],all_origins=True)[0], connection_fallback="flow_endpoint")]
    if name=='PV':return [{"anchor":"portal_common_trunk", "connection_fallback":"flow_endpoint",
                          "position":"fractions","fractions":[.2,.5,.8]}]
    if name == 'MPA':
        return [{'anchor': 'mpa_connected_trunk', 'connection_fallback': 'flow_endpoint',
                 'position': 'fractions', 'fractions': [.3]}]
    if name in {'LPA','RPA'}:
        return [{"anchor": "label_reference_branch", "path_selection": "unique", "position": "fixed_spacing",
                 "count": 1, "spacing_mm": 8.0, "connection_fallback": "flow_endpoint"}]
    if name in {'LTS','RTS','SSS','StrS'}:return reference(fractions=[.1], selection="longest")
    if name in {'BCT','LSA'}:
        return _aortic_branch_placements()
    if name in {'RBCT','CCA'}:return [dict(reference(offset=10.)[0], inlet_selection="lowest_z")]
    if name == 'LBCT':return reference(offset=10.)
    if name in {'SMV','SV'}:
        return [{"anchor":"portal_inlet","connection_fallback":"flow_endpoint","position":"near","offset_mm":8.}]
    if name == 'ACA':
        return [dict(reference(fractions=[.1], all_origins=True)[0], connection_fallback="flow_endpoint")]
    if name in {'LPCA', 'RPCA'}:
        return [{"anchor": "continuous_pca_inlet", "position": "fractions", "fractions": [.1]}]
    if name in {'LMCA', 'RMCA'}:
        return [{"anchor": "continuous_mca_exit", "connection_fallback": "flow_endpoint",
                 "path_selection": "unique", "position": "fractions", "fractions": [.2]}]
    return reference(offset=5., selection="longest")


def default_label_plane_rules():
    names = ("AAO","MPA","ARCH","DAO","RPA","LPA","HA","SMA","LRA","RRA",
             "PV","SMV","SV","LVA","RVA","RICA","BA","LTS","SSS","RTS","StrS",
             "LPCA","RPCA","LMCA","RMCA","ACA","BCT","LCarotid","LSA","LVenousOutflow","RVenousOutflow")
    rules = {}
    for name in names:
        placements = default_label_placements(name)
        count = 0 if name in {"ARCH", "HA", "SMA", "LTS", "RTS", "SSS", "StrS"} else sum(placement_count(spec) for spec in placements)
        rules[name] = {**LABEL_LAYOUT_DEFAULTS, "plane_mode":"landmark", "plane_count":count,
                       "spacing_ratio":1/3 if count==2 else .3, "placements":placements}
    rules["LCarotid"]["when_labels_present"] = {
        "labels": ["AAO", "ARCH"],
        "plane_count": 1,
        "placements": _aortic_branch_placements(),
    }
    return rules


def _validate_label_names(name, field, labels):
    if (not isinstance(labels, list) or not labels
            or any(not isinstance(label, str) or not label or label.strip() != label for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError(f"{name}.{field} must contain distinct, non-empty label names")


def placement_count(spec):
    if spec["position"] == "fractions":
        return len(spec["fractions"])
    if spec["position"] == "fixed_spacing":
        return spec["count"]
    return 1


def _validate_placement(name, placement, *, allow_fallback=True):
    fields = {"anchor","position","offset_mm","fractions","level","path_selection","scope",
              "fallback","when_connected_to","otherwise_level","fraction_reference","inlet_selection","outlet_selection","connection_fallback","fraction_range",
              "reference_labels", "count", "spacing_mm", "flow_direction_fallback"}
    if not isinstance(placement,dict) or set(placement)-fields:
        raise ValueError(f"Invalid placement fields for {name}")
    anchor=placement.get("anchor")
    if not isinstance(anchor,str) or anchor not in LANDMARK_ANCHORS:
        raise ValueError(f"Unknown placement anchor for {name}")
    if "reference_labels" in placement:
        if anchor != "label_reference_branch":
            raise ValueError(f"{name}.reference_labels requires label_reference_branch")
        _validate_label_names(name, "reference_labels", placement["reference_labels"])
    choice=placement.get("path_selection","unique")
    if not isinstance(choice,str) or choice not in {"unique","longest","hf_longest","longest_fh_span","lowest_fh_endpoint","all"}:
        raise ValueError(f"{name} has an unsupported placement path_selection")
    if choice == "lowest_fh_endpoint" and anchor != "label_branch":
        raise ValueError(f"{name}: lowest_fh_endpoint requires label_branch")
    if "path_selection" in placement and anchor not in {"label_level","label_terminal","label_trunk","label_reference","label_branch","label_reference_branch","mca_ica_exit","continuous_mca_exit","flow_inlet_branch","flow_outlet_branch","portal_branch"}:
        raise ValueError(f"{name} path_selection applies only to label-level/interval anchors")
    if choice in FH_BRANCH_POLICIES and anchor not in {"label_branch", "label_reference_branch", "flow_inlet_branch", "flow_outlet_branch", "portal_branch"}:
        raise ValueError(f"{name}: {choice} requires a single-label branch anchor")
    spatial_endpoints = {"lowest_z", "highest_fh", "leftmost", "rightmost", "anterior"}
    for field, anchors in (("inlet_selection", {"flow_inlet_branch", "label_reference_branch"}),
                           ("outlet_selection", {"flow_outlet_branch"})):
        if field not in placement:
            continue
        allowed = spatial_endpoints | ({"any", "terminal"} if anchor != "label_reference_branch" else {"any"})
        selector = placement[field]
        if anchor not in anchors or not isinstance(selector, str) or selector not in allowed:
            raise ValueError(f"{name}: {field} requires a supported anchor and endpoint selector")
    if "connection_fallback" in placement and (not isinstance(placement["connection_fallback"],str) or placement["connection_fallback"] not in {"none", "flow_endpoint"} or
            not supports_connection_flow_fallback(name, anchor)):
        raise ValueError(f"{name}: connection_fallback is unavailable for this label and anchor")
    position=placement.get("position")
    if not isinstance(position,str) or position not in {"near","fractions","random","before_end","after_start","fixed_spacing"}:
        raise ValueError(f"{name} placement position must be near, fractions, random, before_end, after_start or fixed_spacing")
    if anchor == "portal_common_trunk" and (name != "PV" or position not in {"fractions", "random", "fixed_spacing"}):
        raise ValueError(f"{name}: portal_common_trunk requires PV and fractions, random or fixed_spacing positioning")
    if anchor == "portal_inlet" and (name not in {"SMV", "SV"} or position not in {"near", "fractions"}):
        raise ValueError(f"{name}: portal_inlet requires SMV or SV and near or fractions positioning")
    if anchor == "ba_lpca_anterior_entry" and (name != "LPCA" or position not in {"fractions", "random"}):
        raise ValueError(f"{name}: ba_lpca_anterior_entry requires LPCA and fractions or random positioning")
    if anchor in {"ba_pca_shortest_entry", "ba_pca_medial_entry", "pca_medial_inlet"} and (name not in {"LPCA", "RPCA"} or position not in {"fractions", "random"}):
        raise ValueError(f"{name}: {anchor} requires PCA and fractions or random positioning")
    if anchor == "continuous_pca_inlet" and (name not in {"LPCA", "RPCA"} or position != "fractions"):
        raise ValueError(f"{name}: continuous_pca_inlet requires LPCA or RPCA and fractions positioning")
    if anchor in {"mca_ica_exit", "continuous_mca_exit"} and (name not in {"LMCA", "RMCA"} or position not in {"fractions", "random"}):
        raise ValueError(f"{name}: {anchor} requires LMCA or RMCA and fractions or random positioning")
    if anchor == "mpa_connected_trunk" and (name != "MPA" or position not in {"fractions", "random"}):
        raise ValueError(f"{name}: mpa_connected_trunk requires MPA and fractions or random positioning")
    if position in {"before_end","after_start"} and anchor not in {"label_level","label_terminal","label_longest","label_trunk","label_branch","flow_inlet_branch","flow_outlet_branch"}:
        raise ValueError(f"{name} {position} requires a label path-property anchor")
    if "scope" in placement and (anchor not in {"label_level","label_terminal","label_longest","label_trunk","label_branch","flow_inlet_branch","flow_outlet_branch"}
                                  or not isinstance(placement["scope"],str)
                                  or placement["scope"] not in {"component","label"}):
        raise ValueError(f"{name} scope must be component or label for path-property anchors")
    if "fraction_reference" in placement and (position not in {"fractions", "random"} or
            anchor not in {"label_level", "label_terminal", "label_longest", "label_trunk", "label_branch", "flow_inlet_branch", "flow_outlet_branch"} or
            placement["fraction_reference"] not in {"flow_start", "flow_end"}):
        raise ValueError(f"{name} fraction_reference requires fractions or random on a label path and flow_start or flow_end")
    if "flow_direction_fallback" in placement and (placement["flow_direction_fallback"] != "midpoint"
            or name != "BA" or position != "after_start" or anchor != "label_branch"
            or placement.get("path_selection") != "longest_fh_span"):
        raise ValueError(f"{name}: midpoint flow-direction fallback requires BA, after_start and longest_fh_span")
    if "fraction_range" in placement and position != "random":
        raise ValueError(f"{name}: fraction_range requires position=random")
    if position != "fixed_spacing" and {"count", "spacing_mm"} & placement.keys():
        raise ValueError(f"{name}: count and spacing_mm require position=fixed_spacing")
    if position == "fixed_spacing":
        count, spacing = placement.get("count"), placement.get("spacing_mm")
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100000:
            raise ValueError(f"{name}: fixed spacing requires a plane count from 1 to 100000")
        if isinstance(spacing, bool) or not isinstance(spacing, (float, int)) or not math.isfinite(spacing) or spacing <= 0:
            raise ValueError(f"{name}: fixed spacing requires positive spacing in mm")
        if {"offset_mm", "fractions"} & placement.keys():
            raise ValueError(f"{name}: fixed spacing uses count and spacing_mm")
    elif position == "random":
        bounds = placement.get("fraction_range", [0.1, 0.9])
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in bounds)
                or not 0 < bounds[0] < bounds[1] < 1):
            raise ValueError(f"{name}.fraction_range must contain two increasing fractions inside (0, 1)")
        if "fractions" in placement:
            raise ValueError(f"{name}: random placements use fraction_range instead of fixed fractions")
        count = 1
    elif position=="fractions":
        values=placement.get("fractions")
        if not isinstance(values,list) or not values or any(isinstance(x,bool) or not isinstance(x,(int,float))
            or not math.isfinite(x) or not 0<x<1 for x in values):
            raise ValueError(f"{name} placement fractions must be inside (0, 1)")
        count=len(values)
    else:
        offset=placement.get("offset_mm",5.)
        if isinstance(offset,bool) or not isinstance(offset,(int,float)) or not math.isfinite(offset) or offset<0:
            raise ValueError(f"{name} placement offset_mm must be finite and non-negative")
        count=1
    if anchor=="label_level":
        level=placement.get("level",1)
        if isinstance(level,bool) or not isinstance(level,int) or level<1:
            raise ValueError(f"{name} placement level must be a positive integer (L1 = 1)")
    if "fallback" in placement or "when_connected_to" in placement or "otherwise_level" in placement:
        raise ValueError(f"{name}: fallback placements and alternate levels are no longer supported; choose one explicit anchor/level")
    return count


def normalize_label_plane_rules(value):
    """Validate complete rules; missing labels are disabled, never filled in."""
    if not isinstance(value, dict):
        raise ValueError("planes.label_rules must be an object keyed by label name or numeric id")
    defaults = default_label_plane_rules()
    result = {}
    allowed = {"plane_count", "spacing_ratio", "main_path", "placements", "when_labels_present"} | set(LABEL_LAYOUT_DEFAULTS)
    for name, raw in value.items():
        name = str(name).strip()
        if isinstance(raw, int) and not isinstance(raw, bool):
            raw = {"plane_count": raw}
        if not name or not isinstance(raw, dict):
            raise ValueError("Each label plane rule needs a non-empty label and a count or object")
        raw = dict(raw)
        # Read older saved plans without letting stale indices or PV adjacency
        # requirements override automatic root selection.
        for obsolete in ("reason", "path_index", "segment_index", "require_pv_connection"):
            raw.pop(obsolete, None)
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"Unknown plane rule fields for {name}: {sorted(unknown)}")
        # Explicit old plans retain their old layout. Only new landmark plans
        # invoke semantic anchors, and they never use the old root selector.
        rule = {**LABEL_LAYOUT_DEFAULTS, "plane_count": defaults.get(name, {}).get("plane_count", 1),
                "spacing_ratio": defaults.get(name, {}).get("spacing_ratio", .3),
                "main_path": default_main_path(name)}
        if "placements" in raw:
            rule["plane_mode"] = "landmark"
        rule.update(raw)
        count = rule["plane_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count < -1:
            raise ValueError(f"{name}.plane_count must be -1 (all that fit), 0 (disabled), or a positive integer")
        # Changing the count alone also changes the standard proportional layout.
        if "plane_count" in raw and "spacing_ratio" not in raw:
            rule["spacing_ratio"] = 1 / 3 if count == 2 else 0.3
        ratio = float(rule["spacing_ratio"])
        if not math.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError(f"{name}.spacing_ratio must be finite and in (0, 1]")
        rule["spacing_ratio"] = ratio
        if rule["plane_mode"] != "landmark" and (not isinstance(rule["main_path"], str) or rule["main_path"] not in {"inflow", "outflow"}):
            raise ValueError(f"{name}.main_path must be inflow or outflow")
        for key, choices in {
            "plane_mode": {"fixed_step", "uniform", "anchored_offset", "count", "distance", "landmark"},
            "anchor": {"start", "center", "end", "junction"},
            "direction": {"toward_start", "toward_end", "both"},
            "spacing_mode": {"fraction", "distance"},
        }.items():
            if not isinstance(rule[key], str) or rule[key] not in choices:
                raise ValueError(f"{name}.{key} must be one of {sorted(choices)}")
        for key in ("cross_section_distance", "start_distance", "end_distance", "anchor_offset_mm",
                    "fov_boundary_max_fraction"):
            if rule[key] is None and key == "fov_boundary_max_fraction":
                continue
            number = float(rule[key])
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{name}.{key} must be finite and non-negative")
            if key == "cross_section_distance" and number <= 0:
                raise ValueError(f"{name}.{key} must be positive")
            if key == "fov_boundary_max_fraction" and number > 1:
                raise ValueError(f"{name}.{key} must be in [0, 1]")
            rule[key] = number
        for key in ("segmentation_filter", "fov_boundary_filter"):
            if rule[key] is not None and not isinstance(rule[key], bool):
                raise ValueError(f"{name}.{key} must be a boolean or null (inherit)")
        for key in ("smoothing_window", "smoothing_polyorder", "inter_time"):
            number = rule[key]
            if number is not None and (isinstance(number, bool) or not isinstance(number, int)
                                       or number < (0 if key == "smoothing_polyorder" else 1)):
                raise ValueError(f"{name}.{key} must be an integer or null (inherit)")
        custom_smoothing = {key: rule[key] for key in SMOOTHING_DEFAULTS if rule[key] is not None}
        if custom_smoothing:
            validated = smoothing_options(custom_smoothing)
            rule.update({key: validated[key] for key in custom_smoothing})
        if "when_labels_present" in rule:
            condition = rule["when_labels_present"]
            if (rule["plane_mode"] != "landmark" or not isinstance(condition, dict)
                    or set(condition) != {"labels", "plane_count", "placements"}):
                raise ValueError(f"{name}.when_labels_present requires a landmark rule with labels, plane_count and placements")
            _validate_label_names(name, "when_labels_present.labels", condition["labels"])
            placements = condition["placements"]
            alternate_count = condition["plane_count"]
            if (not isinstance(placements, list) or not placements
                    or isinstance(alternate_count, bool) or not isinstance(alternate_count, int)
                    or alternate_count != sum(_validate_placement(name, spec) for spec in placements)):
                raise ValueError(f"{name}.when_labels_present.plane_count must match the alternate placement positions")
            rule["when_labels_present"] = copy.deepcopy(condition)
        if rule["plane_mode"] == "landmark":
            rule.pop("main_path", None)
            placements = rule.get("placements", default_label_placements(name))
            if not isinstance(placements, list) or (count != 0 and not placements):
                raise ValueError(f"{name}.placements must be an array with placements for enabled rules")
            # Read the retired R12 spelling as the legacy direct-fork anchor.
            placements = [dict(p, anchor="ba_pca_fork_entry")
                          if isinstance(p, dict) and p.get("anchor") == "noncommunicating_ba_pca" else p
                          for p in placements]
            total = sum(_validate_placement(name, placement) for placement in placements)
            if count not in (0, total):
                raise ValueError(f"{name}.plane_count must be 0 or match its {total} placement positions")
            rule["placements"] = copy.deepcopy(placements)
        result[name] = rule
    return result


def load_plane_rules_file(path):
    """Read a complete standalone plan; no default labels are merged into it."""
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Plane config must contain a JSON object: {source}")
    return normalize_label_plane_rules(payload.get("label_rules", payload))


def save_plane_rules_file(path, rules):
    """Atomically save the same standalone format consumed by CLI and GUI."""
    rules = normalize_label_plane_rules(rules)
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix=".plane_rules_", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump({"label_rules": rules}, handle, indent=2)
            handle.write("\n")
        mode = stat.S_IMODE(destination.stat().st_mode) if destination.exists() else 0o644
        os.chmod(temporary, mode)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return str(destination)
