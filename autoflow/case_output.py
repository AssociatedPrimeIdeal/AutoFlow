"""Portable names and persistent ownership for case output directories."""

from dataclasses import replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import unicodedata
from uuid import uuid4


_RECEIPT = ".autoflow-case"
_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WINDOWS_DEVICE = re.compile(r"^(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])$", re.I)


def _safe_component(value, limit=104):
    name = unicodedata.normalize("NFKC", str(value or ""))
    name = re.sub(r"\s+", "_", _INVALID.sub("_", name)).strip(" .")
    name = name.encode("utf8")[:limit].decode("utf8", errors="ignore").rstrip(" .") or "case"
    if _WINDOWS_DEVICE.fullmatch(name.partition(".")[0]):
        name = "_" + name
    return name


def case_venc_mode(case):
    """Return the selected acquisition mode, including the default for DV files."""
    metadata = getattr(case, "metadata", {}) or {}
    dual = metadata.get("dual_venc") or {}
    mode = str(metadata.get("dual_venc_mode") or dual.get("selected_mode") or "").lower()
    if mode in {"lv", "hv", "dv"}:
        return mode
    return "dv" if metadata.get("is_dual_venc") or dual.get("enabled") else ""


def with_case_venc_mode(case, mode):
    if mode and case_venc_mode(case):
        return replace(case, metadata={**case.metadata, "dual_venc_mode": mode})
    return case


def case_directory_name(case):
    mode = case_venc_mode(case)
    suffix = f"__{mode.upper()}" if mode else ""
    stem = Path(case.input_path).stem
    label = getattr(case, "output_name", "") or stem
    group = str(getattr(case, "source_group", "") or "").strip("/")
    discovery_token = re.sub(r"[^A-Za-z0-9._-]+", "_", group).strip("._-") or "group"
    if group and label == f"{stem}__{discovery_token}":
        label = stem
    dicom = (getattr(case, "metadata", None) or {}).get("dicom_source_directory")
    if dicom and label == stem:
        label = Path(dicom).name or stem
    if group:
        token = _safe_component(group, 40)
        if label.casefold().endswith(("__" + token).casefold()):
            label = label[:-(len(token) + 2)]
        suffix = f"__{token}" + suffix
    return _safe_component(label, 104 - len(suffix.encode("utf8"))) + suffix


def case_output_id(case, entrypoint):
    metadata = getattr(case, "metadata", None) or {}
    source = metadata.get("dicom_source_directory") or case.input_path
    path = os.path.normcase(os.path.realpath(source))
    identity = (entrypoint, path, str(getattr(case, "source_group", "") or "").strip("/"),
                case_venc_mode(case))
    # A DICOM re-import can supersede a legacy conversion of the same folder.
    # Bind calibrated results separately so old measurements and masks survive.
    preview = metadata.get("preview") or {}
    if metadata.get("dicom_source_directory") and preview.get("stored_affine_ras") is not None:
        identity += (preview.get("shape"), preview["stored_affine_ras"])
    return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode("utf8")).hexdigest()


def _owner(directory):
    if directory.is_symlink():
        return None
    try:
        return (directory / _RECEIPT).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None


def case_output_directory(root, name, identity, *, reserve=False):
    """Find an existing case binding or reserve an unused directory atomically."""
    root = Path(root).expanduser()
    names = [name, *(f"{name}__{identity[:n]}" for n in (8, 16, 32, 64))]
    if reserve:
        root.mkdir(parents=True, exist_ok=True)
    try:
        entries = {entry.name.casefold(): entry for entry in root.iterdir()}
    except FileNotFoundError:
        entries = {}
    for candidate in names:
        existing = entries.get(candidate.casefold())
        if existing is not None and _owner(existing) == identity:
            return str(existing)
    for candidate in names:
        if candidate.casefold() in entries:
            continue
        directory = root / candidate
        if not reserve:
            return str(directory)
        staged = root / f".autoflow-case-{uuid4().hex}"
        staged.mkdir()
        receipt = staged / _RECEIPT
        try:
            receipt.write_text(identity + "\n", encoding="ascii")
            try:
                staged.rename(directory)
            except OSError:
                if not directory.exists():
                    raise
                if _owner(directory) == identity:
                    return str(directory)
                continue
        finally:
            if staged.exists():
                receipt.unlink(missing_ok=True)
                staged.rmdir()
        return str(directory)
    raise FileExistsError(f"No free case directory for {name!r} under {root}")


def timestamped_export_path(directory, filename, *, now=None):
    """Suggest an unused local-time filename for an explicit export."""
    filename = Path(filename)
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    stem = f"{filename.stem}_{stamp}"
    base = Path(directory) / f"{stem}{filename.suffix}"
    index = 2
    while base.exists():
        base = Path(directory) / f"{stem}_{index:02}{filename.suffix}"
        index += 1
    return str(base)
