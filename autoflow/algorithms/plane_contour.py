"""Small seeded plane cuts; no model inference or full-volume filtering."""
import numpy as np
from scipy.ndimage import map_coordinates, label, binary_fill_holes, gaussian_filter, binary_dilation
from skimage.measure import find_contours, approximate_polygon
from skimage.filters import threshold_otsu
from skimage.segmentation import morphological_chan_vese
from ..task_control import check_cancelled


def automatic_lumen_contours(plane, mask, spacing, *, mag=None, flow=None, reference=None, labels=None):
    """Return phase-specific replacement polygons near the plane centre.

    Prefer the active segmentation. Without it, threshold only the sampled
    magnitude/velocity product. Never jump to a vessel beyond 3 mm of the seed
    or accept a lumen truncated by the local sampling window.
    """
    spacing = np.asarray(spacing, float)
    normal = np.asarray(plane.normal, float) / np.linalg.norm(plane.normal)
    u = np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    source = mask if mask is not None else flow
    if source is None:
        return {}, 'No segmentation or velocity image is available.'
    nt = source.shape[3] if source.ndim >= 4 else 1
    step = max(.35, min(float(np.min(spacing)) / 2, 1.))
    operations, missing = {}, []
    for t in range(nt):
        check_cancelled()
        polygon = None
        for radius in (16., 32., 64.):
            axis = np.linspace(-radius, radius, int(np.ceil(2*radius/step)) + 1)
            xx, yy = np.meshgrid(axis, axis, indexing='ij')
            points = (np.asarray(plane.center)[:, None] + u[:, None]*xx.ravel()
                      + v[:, None]*yy.ravel()) / spacing[:, None]
            def sample(array, order=1):
                return map_coordinates(np.asarray(array, np.float32), points,
                                       order=order, mode='constant', cval=0).reshape(xx.shape)
            refinement_allowed = None
            if mask is not None:
                frame = mask[..., min(t, mask.shape[3]-1)] if mask.ndim == 4 else mask
                target = int(getattr(plane, 'segmentation_label', 0) or 0)
                if labels is not None and target > 0:
                    label_frame = labels[..., min(t, labels.shape[3]-1)] if labels.ndim == 4 else labels
                    frame = np.asarray(frame, bool) & (label_frame == target)
                    cut_labels = sample(label_frame, order=0)
                    refinement_allowed = (cut_labels == 0) | (cut_labels == target)
                sampled = sample(frame)
                binary = sampled >= .5
            else:
                velocity = flow[..., t, :]
                speed = np.sqrt(sum(sample(velocity[..., c])**2 for c in range(3)))
                amplitude = sample(mag[..., min(t, mag.shape[3]-1)] if mag.ndim == 4 else mag) if mag is not None else np.ones_like(speed)
                image = gaussian_filter(np.maximum(amplitude, 0)*speed, .7)
                finite = image[np.isfinite(image)]
                if not finite.size or np.max(finite) <= 0:
                    break
                binary = image > max(threshold_otsu(finite), .15*float(np.max(finite)))
            components, count = label(binary)
            seed = np.array(binary.shape)//2
            component = int(components[tuple(seed)])
            if not component:
                candidates = np.argwhere(binary)
                if not len(candidates):
                    break
                distances = np.sum((candidates-seed)**2, axis=1)
                nearest = candidates[np.argmin(distances)]
                if np.sqrt(np.min(distances))*(axis[1]-axis[0]) > 3.:
                    break
                component = int(components[tuple(nearest)])
            lumen = binary_fill_holes(components == component)
            if mask is None:
                selected = points[:, lumen.ravel()]
                shape = np.asarray(flow.shape[:3])[:, None]
                if np.any(selected < .5) or np.any(selected > shape-1.5):
                    break  # An image border is not evidence of a lumen wall.
            if any(np.any(edge) for edge in (lumen[0], lumen[-1], lumen[:, 0], lumen[:, -1])):
                continue
            if np.count_nonzero(lumen) < 4:
                break
            if mask is not None:
                if reference is not None:
                    image = sample(reference[..., min(t, reference.shape[3]-1)] if reference.ndim == 4 else reference)
                elif mag is not None and flow is not None:
                    amplitude = sample(mag[..., min(t, mag.shape[3]-1)] if mag.ndim == 4 else mag)
                    speed = np.sqrt(sum(sample(flow[..., t, c])**2 for c in range(3)))
                    image = amplitude*speed
                else:
                    image = None
                if image is not None:
                    lumen = _refine_lumen_image(lumen, image, axis[1]-axis[0], np.min(spacing), allowed=refinement_allowed)
            contours = find_contours(gaussian_filter(lumen.astype(float), .5), .5)
            if not contours:
                break
            contour = max(contours, key=len)
            polygon = np.column_stack([np.interp(contour[:, c], np.arange(len(axis)), axis) for c in range(2)])
            polygon = approximate_polygon(polygon, tolerance=.12)
            break
        if polygon is not None and len(polygon) >= 3:
            operations[str(t)] = [{'mode': 'replace', 'polygon': polygon.tolist()}]
        else:
            missing.append(t)
    message = ('Automatic contour unavailable in phases '+', '.join(map(str, missing))+
               '; review or draw the ROI manually.') if missing else ''
    return operations, message


def _refine_lumen_image(lumen, image, step, voxel_mm, *, allowed=None):
    """Bounded image-driven correction of a segmentation seed, in local 2D."""
    occupied = np.argwhere(lumen)
    margin = max(2, int(np.ceil(voxel_mm/step)))
    lo = np.maximum(0, occupied.min(axis=0)-margin-1)
    hi = np.minimum(lumen.shape, occupied.max(axis=0)+margin+2)
    slices = tuple(slice(a,b) for a,b in zip(lo,hi))
    initial = lumen[slices]
    patch = np.nan_to_num(image[slices], nan=0., posinf=0., neginf=0.).astype(np.float32)
    domain = binary_dilation(initial, iterations=margin)
    if allowed is not None:
        domain &= np.asarray(allowed, bool)[slices]
    ring = domain & ~initial
    if not np.any(ring):
        return lumen
    low, high = np.percentile(patch[domain], [5,95])
    if high-low <= 1e-7 or np.percentile(patch[initial], 90)-np.median(patch[ring]) < .12*(high-low):
        return lumen  # No local image evidence for moving the seed boundary.
    normalized = np.clip((patch-low)/(high-low),0.,1.)
    candidate = morphological_chan_vese(normalized, 8, init_level_set=initial, smoothing=1).astype(bool)
    candidate &= domain
    components, count = label(candidate)
    if not count:
        return lumen
    scores = np.bincount(components[initial].ravel(), minlength=count+1)
    scores[0] = 0
    if not np.any(scores):
        return lumen
    candidate = binary_fill_holes(components == int(np.argmax(scores)))
    size = np.count_nonzero(candidate)
    if not .35*np.count_nonzero(initial) <= size <= 2.5*np.count_nonzero(initial):
        return lumen
    displacement = np.linalg.norm(np.argwhere(candidate).mean(axis=0)-np.argwhere(initial).mean(axis=0))*step
    if displacement > 1.5*voxel_mm:
        return lumen  # Do not jump to a neighbouring bright vessel.
    result = lumen.copy()
    result[slices] = candidate
    return result
