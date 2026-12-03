"""Portable workspaces with a JSON state manifest and typed numerical arrays."""

from dataclasses import fields
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .core.models import DerivedResults, Workspace
from .core.output import atomic_json_write
from .task_control import check_cancelled


def _current_review_keys(workspace):
    # Live issue IDs include array identities. Match saved notes to the same
    # rule and objects before rebinding them to the reopened workspace.
    from .quality import build_quality_report
    from .qc_locations import iter_issues

    return {(issue["id"], tuple(issue["plane_ids"]), tuple(issue["path_ids"])): issue
            for issue in iter_issues(build_quality_report(workspace))
            if issue.get("validity") == "current"}


def save_workspace_file(path, workspace):
    target = Path(path)
    if target.suffix.lower() == ".json":
        return atomic_json_write(target, workspace.snapshot_dict())
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=".autoflow-", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=1) as archive:
            arrays = {}

            def encode(value):
                check_cancelled()
                if isinstance(value, np.generic):
                    return value.item()
                if isinstance(value, np.ndarray):
                    # Hold the array until the manifest is complete so IDs cannot be recycled.
                    if id(value) not in arrays:
                        name = f"arrays/{len(arrays)}.npy"
                        with archive.open(name, "w", force_zip64=True) as stream:
                            np.save(stream, value, allow_pickle=False)
                        arrays[id(value)] = (value, name)
                    return {"$array": arrays[id(value)][1]}
                if hasattr(value, "IsA") and value.IsA("vtkDataSet"):
                    from vtkmodules.vtkIOXML import vtkXMLDataSetWriter
                    writer = vtkXMLDataSetWriter.NewWriter(value.GetDataObjectType())
                    if writer is None:
                        raise ValueError(f"Unsupported mesh type: {value.GetClassName()}")
                    writer.SetInputData(value)
                    writer.SetDataModeToBinary()
                    writer.WriteToOutputStringOn()
                    if not writer.Write() or not writer.GetOutputString():
                        raise ValueError("Unable to save the computed mesh")
                    name = f"meshes/{len(archive.filelist)}.{writer.GetDefaultFileExtension()}"
                    archive.writestr(name, writer.GetOutputString())
                    return {"$mesh": name}
                raise TypeError(f"Unsupported workspace value: {type(value).__name__}")

            state = workspace.snapshot_dict(array_value=lambda array: array)
            derived = {f.name: getattr(workspace.derived, f.name) for f in fields(DerivedResults)
                       if f.name not in state["derived"]}
            payload = {"format": "AutoFlow workspace", "version": 1, "state": state,
                       "derived": derived, "cursor": workspace.ortho_cursor,
                       "pending_segmentation_qc": workspace._preprocess_qc_inputs,
                       "streamlines": workspace.streamline_cache, "pathlines": workspace.pathline_cache,
                       "pathline_seeds": workspace.pathline_seed_cache}
            reviews = workspace.input_state.metadata.get("quality_reviews", {})
            if reviews:
                payload["reviewed_issues"] = [
                    [rule, plane_ids, path_ids, issue["issue_id"]]
                    for (rule, plane_ids, path_ids), issue in _current_review_keys(workspace).items()
                    if issue["issue_id"] in reviews]
            manifest = json.dumps(payload, default=encode, ensure_ascii=False, separators=(",", ":"))
            archive.writestr("workspace.json", manifest)
        check_cancelled()
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return str(target)


def load_workspace_file(path):
    path = Path(path)
    ws = Workspace()
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as stream:
            state = json.load(stream)
        if not isinstance(state, dict) or "paths" not in state or "data_loaded" not in state:
            raise ValueError("Select an AutoFlow workspace snapshot")
        ws.restore_dict(state)
    else:
        with ZipFile(path) as archive:
            arrays = {}

            def decode(value):
                if value.keys() == {"$array"}:
                    name = value["$array"]
                    if name not in arrays:
                        check_cancelled()
                        with archive.open(name) as stream:
                            arrays[name] = np.load(stream, allow_pickle=False)
                    return arrays[name]
                if value.keys() == {"$mesh"}:
                    import pyvista as pv
                    from vtkmodules import vtkIOXML
                    readers = {".vtp": vtkIOXML.vtkXMLPolyDataReader, ".vti": vtkIOXML.vtkXMLImageDataReader,
                               ".vtu": vtkIOXML.vtkXMLUnstructuredGridReader, ".vts": vtkIOXML.vtkXMLStructuredGridReader,
                               ".vtr": vtkIOXML.vtkXMLRectilinearGridReader}
                    reader = readers[Path(value["$mesh"]).suffix]()
                    reader.ReadFromInputStringOn()
                    reader.SetInputString(archive.read(value["$mesh"]).decode("utf8"))
                    reader.Update()
                    if reader.GetErrorCode() or reader.GetOutput() is None:
                        raise ValueError("Unable to read a saved mesh")
                    return pv.wrap(reader.GetOutput())
                return value

            payload = json.loads(archive.read("workspace.json"), object_hook=decode)
            if payload.get("format") != "AutoFlow workspace" or payload.get("version") != 1:
                raise ValueError("Unsupported AutoFlow workspace format")
        ws.restore_dict(payload["state"])
        for field in fields(DerivedResults):
            if field.name in payload["derived"]:
                setattr(ws.derived, field.name, payload["derived"][field.name])
        ws._preprocess_qc_inputs = payload.get("pending_segmentation_qc")
        ws.ortho_cursor = np.asarray(payload["cursor"], dtype=int)
        ws.streamline_cache = {int(t): v for t, v in payload["streamlines"].items()}
        ws.pathline_cache = {int(i): {int(t): v for t, v in frames.items()}
                             for i, frames in payload["pathlines"].items()}
        ws.pathline_seed_cache = {int(i): v for i, v in payload["pathline_seeds"].items()}
        if payload.get("reviewed_issues"):
            current = _current_review_keys(ws)
            reviews = ws.input_state.metadata["quality_reviews"]
            for rule, plane_ids, path_ids, previous in payload["reviewed_issues"]:
                issue = current.get((rule, tuple(plane_ids), tuple(path_ids)))
                if issue and previous in reviews:
                    reviews[issue["issue_id"]] = dict(reviews.pop(previous),
                                                      dependency_signature=issue["dependency_signature"])

    ws.paths.workspace_path = str(path.resolve())
    return ws
