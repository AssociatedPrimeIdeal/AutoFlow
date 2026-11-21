"""Small seeded plane cuts; no model inference or full-volume filtering."""
import numpy as np
from scipy.ndimage import map_coordinates, label, binary_fill_holes, gaussian_filter, binary_dilation
from skimage.measure import find_contours, approximate_polygon
from skimage.filters import threshold_otsu
from skimage.segmentation import morphological_chan_vese
from ..task_control import check_cancelled


def automatic_lumen_contours(plane, mask, spacing, *, mag=None, flow=None, reference=None, labels=None,
                             label_by_phase=None):
    """Return phase-specific contours for the component at the plane centre.

    A labelled cut uses the label at the exact centre and keeps its local
    connected component. When supplied, label_by_phase receives the owners of
    successful labelled cuts. The image-only fallback can search within 3 mm.
    """
    spacing = np.asarray(spacing, float)
    center = np.asarray(plane.center, float)
    normal = np.asarray(plane.normal, float) / np.linalg.norm(plane.normal)
    u = np.cross(np.eye(3)[np.argmin(np.abs(normal))], normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    source = mask if mask is not None else flow
    if source is None:
        return {}, 'No segmentation or velocity image is available.'
    use_labels = mask is not None and labels is not None
    if use_labels and labels.shape[:3] != mask.shape[:3]:
        raise ValueError("Contour labels and support mask must share the same spatial grid.")
    nt = flow.shape[3] if flow is not None else max(_frame_count(source), _frame_count(labels))
    step = max(.35, min(float(np.min(spacing)) / 2, 1.))
    operations, missing = {}, []
    for t in range(nt):
        check_cancelled()
        frame = _frame_at(mask, t)
        label_frame = _frame_at(labels, t) if use_labels else None
        phase_operations = []
        for radius in (16., 32., 64.):
            half_samples = int(np.ceil(radius / step))
            axis = np.linspace(-radius, radius, 2 * half_samples + 1)
            xx, yy = np.meshgrid(axis, axis, indexing='ij')
            points = (center[:, None] + u[:, None]*xx.ravel()
                      + v[:, None]*yy.ravel()) / spacing[:, None]
            seed = (half_samples, half_samples)

            def sample(array, order=1):
                return map_coordinates(array, points, output=np.float32 if order else None,
                                       order=order, mode='constant' if order else 'grid-constant',
                                       cval=0, prefilter=False).reshape(xx.shape)

            if label_frame is not None:
                cut_labels = sample(label_frame, order=0)
                target = cut_labels[seed]
                if target <= 0:
                    break
                binary = (cut_labels == target) & sample(frame, order=0).astype(bool, copy=False)
            elif frame is not None:
                binary = sample(frame) >= .5
            else:
                velocity = flow[..., t, :]
                speed = np.sqrt(sum(sample(velocity[..., c])**2 for c in range(3)))
                amplitude = sample(_frame_at(mag, t)) if mag is not None else 1.
                image = gaussian_filter(np.maximum(amplitude, 0)*speed, .7)
                finite = image[np.isfinite(image)]
                if not finite.size or np.max(finite) <= 0:
                    break
                binary = image > max(threshold_otsu(finite), .15*float(np.max(finite)))
            components, _ = label(binary)
            component = int(components[seed])
            if not component:
                if frame is not None:
                    break
                candidates = np.argwhere(binary)
                if not len(candidates):
                    break
                distances = np.sum((candidates-seed)**2, axis=1)
                nearest = candidates[np.argmin(distances)]
                if np.sqrt(np.min(distances))*(axis[1]-axis[0]) > 3.:
                    break
                component = int(components[tuple(nearest)])
            component_mask = components == component
            lumen = binary_fill_holes(component_mask)
            if mask is None:
                selected = points[:, lumen.ravel()]
                shape = np.asarray(flow.shape[:3])[:, None]
                if np.any(selected < .5) or np.any(selected > shape-1.5):
                    break  # An image border is not evidence of a lumen wall.
            if any(np.any(edge) for edge in (lumen[0], lumen[-1], lumen[:, 0], lumen[:, -1])):
                continue
            if np.count_nonzero(lumen) < 4:
                break
            if frame is not None and label_frame is None:
                if reference is not None:
                    image = sample(_frame_at(reference, t))
                elif mag is not None and flow is not None:
                    amplitude = sample(_frame_at(mag, t))
                    speed = np.sqrt(sum(sample(flow[..., t, c])**2 for c in range(3)))
                    image = amplitude*speed
                else:
                    image = None
                if image is not None:
                    lumen = _refine_lumen_image(lumen, image, axis[1]-axis[0], np.min(spacing))
            contours = find_contours(gaussian_filter(lumen.astype(float), .5), .5)
            if not contours:
                break
            polygon = _contour_polygon(max(contours, key=len), axis)
            if len(polygon) >= 3:
                phase_operations.append({'mode': 'replace', 'polygon': polygon.tolist()})
                if label_frame is not None:
                    if label_by_phase is not None:
                        label_by_phase[t] = int(target)
                    holes = lumen & ~component_mask
                    for contour in find_contours(gaussian_filter(holes.astype(float), .5), .5):
                        ring = _contour_polygon(contour, axis)
                        if len(ring) >= 3:
                            phase_operations.append({'mode': 'remove', 'polygon': ring.tolist()})
            break
        if phase_operations:
            operations[str(t)] = phase_operations
        else:
            missing.append(t)
    message = ('Automatic contour unavailable in phases '+', '.join(map(str, missing))+
               '; review or draw the ROI manually.') if missing else ''
    return operations, message


def _frame_count(array):
    return array.shape[3] if array is not None and array.ndim >= 4 else 1


def _frame_at(array, t):
    if array is None or array.ndim == 3:
        return array
    return array[..., min(t, array.shape[3]-1)]


def _contour_polygon(contour, axis):
    indices = np.arange(len(axis))
    uv = np.column_stack([np.interp(coordinates, indices, axis) for coordinates in contour.T])
    return approximate_polygon(uv, tolerance=.12)


def _refine_lumen_image(lumen, image, step, voxel_mm):
    """Bounded image-driven correction of a segmentation seed, in local 2D."""
    occupied = np.argwhere(lumen)
    margin = max(2, int(np.ceil(voxel_mm/step)))
    lo = np.maximum(0, occupied.min(axis=0)-margin-1)
    hi = np.minimum(lumen.shape, occupied.max(axis=0)+margin+2)
    slices = tuple(slice(a,b) for a,b in zip(lo,hi))
    initial = lumen[slices]
    patch = np.nan_to_num(image[slices], nan=0., posinf=0., neginf=0.).astype(np.float32)
    domain = binary_dilation(initial, iterations=margin)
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
