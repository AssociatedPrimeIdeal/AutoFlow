"""GUI appearance of measurement planes in world millimetres."""
import numpy as np
import pyvista as pv
from scipy.ndimage import gaussian_filter1d, map_coordinates
from matplotlib import colormaps

from ..algorithms.surfaces import _extract_surface


def _paint(mesh, rgb, alpha):
    colors = np.empty((mesh.n_points, 4), dtype=np.uint8)
    colors[:, :3] = rgb
    colors[:, 3] = alpha
    mesh.point_data["PlaneRGBA"] = colors
    return mesh


def material_overlay(material, selection):
    if selection == "material":
        return {"glass": "outline", "magnitude": 3, "speed": 5}[material]
    return selection


def _smooth_lumen_surface(lumen, sigma_mm):
    """Smooth closed display loops in physical space, preserving their individual areas."""
    if sigma_mm <= 0:
        return lumen
    edges = lumen.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                        manifold_edges=False, non_manifold_edges=False)
    if not edges.n_lines:
        return lumen
    loops = edges.strip(join=True, max_length=max(1000, edges.n_lines))
    rings = []
    for cell in loops.cell:
        ids = cell.point_ids
        if len(ids) < 4 or ids[0] != ids[-1]:
            return lumen
        points = np.asarray(loops.points[ids], dtype=float)
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        length = distance[-1]
        if length <= 1e-6:
            return lumen
        count = int(np.clip(np.ceil(length / max(.15, sigma_mm / 3)), 24, 1024))
        arc = np.linspace(0., length, count, endpoint=False)
        samples = np.column_stack([np.interp(arc, distance, axis) for axis in points.T])
        center = samples.mean(axis=0)
        smooth = gaussian_filter1d(samples - center, min(sigma_mm / length, .045) * count,
                                   axis=0, mode="wrap")
        original = points[:-1] - center
        source_area = np.linalg.norm(np.cross(original, np.roll(original, -1, axis=0)).sum(axis=0))
        area = np.linalg.norm(np.cross(smooth, np.roll(smooth, -1, axis=0)).sum(axis=0))
        if min(source_area, area) <= 1e-8:
            return lumen
        rings.append(pv.lines_from_points(center + smooth * np.sqrt(source_area / area), close=True))
    if not rings:
        return lumen
    boundary = rings[0] if len(rings) == 1 else pv.merge(rings, merge_points=False)
    filled = boundary.triangulate_contours()
    # Preserve disconnected components and holes if a degenerate cut cannot be filled reliably.
    if not filled.n_faces or not np.isclose(filled.area, lumen.area, rtol=.005, atol=1e-6):
        return lumen
    return filled


def _sample_overlay(lumen, frame, ws, content):
    volume, _title, style = frame
    if volume is None:
        return None
    # A manually drawn polygon can have very few vertices across its interior.
    image = lumen.subdivide_adaptive(max_edge_len=max(0.25, 0.65 * min(ws.resolution)),
                                     max_n_passes=6, max_n_tris=70000)
    points = np.asarray(image.points)
    coords = ((points - np.asarray(ws.origin)) / np.asarray(ws.resolution)).T
    order = 0 if content in (22, 23, 24, 25) else 1
    values = map_coordinates(volume, coords, order=order, mode="constant",
                             cval=np.nan, output=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return None
    limits = style.get("clim")
    if limits is None or not np.isfinite(limits).all():
        limits = np.percentile(values[finite], [2, 98])
    lo, hi = limits
    scaled = np.clip((np.where(finite, values, lo) - lo) / max(hi - lo, 1e-8), 0, 1)
    cmap = style.get("cmap", "gray")
    palette = colormaps[cmap] if cmap in colormaps else colormaps["gray"]
    rgb = np.uint8(255 * palette(scaled)[:, :3])
    return _paint(image, rgb, np.uint8(finite) * 240)


def plane_material(ws, plane, outline, material, region, rim_color=None, *, scalar_frame=None, display_scale=1.0):
    cfg = ws.render_settings.get("plane_render_cfg", {})
    show_inner = cfg.get("show_inner_contour", False)
    selection = cfg.get("inner_content", "material")
    content = material_overlay(material, selection)
    center = np.asarray(plane.center) + np.asarray(ws.origin)
    normal = np.asarray(plane.normal, dtype=float)
    normal = normal / max(np.linalg.norm(normal), 1e-12)
    base_rim = np.asarray(outline.points, dtype=float)
    rim = base_rim if display_scale == 1.0 else center + (base_rim - center) * display_scale
    lumen = None
    if region is not None and region.n_cells:
        lumen = _extract_surface(region).triangulate().clean()
        if lumen.n_faces:
            measured_points = np.asarray(lumen.points)
            if show_inner:
                smoothing = ws.render_settings.get("viewer_display", {}).get("contours", {}).get("smoothing", .8)
                lumen = _smooth_lumen_surface(lumen, smoothing * min(ws.resolution))
            # Enclose the actual ROI, including eccentric or oblique cuts.
            r = base_rim - center
            inward = np.cross(normal, np.roll(r, -1, axis=0) - r)
            limits = np.einsum("ij,ij->i", r, inward)
            if cfg.get("fit_lumen", False) and np.all(abs(limits) > 1e-8):
                scale = max(1., 1.12 * np.max(((measured_points - center) @ inward.T) / limits))
                rim = center + r * (scale * display_scale)
            else:
                # Honour the visible aperture even for off-centre ROIs.
                for vertex, axis in zip(rim, inward):
                    axis = axis * np.sign(np.dot(center-vertex, axis))
                    if lumen.n_points and np.any((lumen.points-vertex) @ axis < -1e-7):
                        lumen = lumen.clip(normal=axis, origin=vertex, invert=False)
                if not lumen.n_faces:
                    lumen = None
        else:
            lumen = None
    disc = pv.PolyData(rim, np.r_[len(rim), np.arange(len(rim))])
    ring = pv.lines_from_points(rim, close=True)
    tint = pv.Color(rim_color).int_rgb if rim_color else [127, 228, 239]
    pieces = [_paint(ring, tint, 255), _paint(disc, [77, 209, 227], 60)]
    if show_inner and lumen is not None:
        edges = lumen.extract_feature_edges(boundary_edges=True, feature_edges=False,
                                            manifold_edges=False, non_manifold_edges=False)
        if isinstance(content, int) and scalar_frame is not None:
            volume, title, style = scalar_frame
            if selection == "material":
                # Magnitude uses local contrast. Speed keeps its fixed scale across phases.
                style = dict(style, clim=None if material == "magnitude" else (0., 140.))
            image = _sample_overlay(lumen, (volume, title, style), ws, content)
            if image is not None:
                pieces.append(image)
        if edges.n_points:
            pieces.append(_paint(edges, [117, 255, 227], 255))
    result = pv.merge(pieces,merge_points=False) if len(pieces)>1 else pieces[0]
    result.field_data["PlaneRim"] = rim
    return result
