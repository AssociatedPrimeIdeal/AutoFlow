"""Independent local centreline between two plane cuts."""
from heapq import heappop, heappush
from itertools import product
import numpy as np
from scipy.ndimage import label, gaussian_filter1d, distance_transform_edt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from ..task_control import check_cancelled


def plane_centerline_distance(planes, mask, spacing, *, phase=0):
    """Crop connected lumen between planes, skeletonize it and measure in mm.

    Coordinates are local millimetres (PlaneData centres already exclude the
    workspace origin). This reference-phase distance does not use the global
    graph and is not the denominator of the voxel-wise pressure gradient.
    """
    result = {'centerline_distance_mm': None, 'distance_phase': int(phase),
              'distance_method': 'local_cropped_lumen_skeleton', 'distance_reason': ''}
    def unavailable(reason):
        return dict(result, distance_reason=reason)
    if mask is None or len(planes) != 2:
        return unavailable('Two planes and segmentation are required.')
    mask = np.asarray(mask, bool)
    if mask.ndim == 4:
        phase = min(max(int(phase), 0), mask.shape[3]-1)
        mask = mask[..., phase]
    spacing = np.asarray(spacing, float)
    centers = np.asarray([p.center for p in planes], float)
    delta = centers[1]-centers[0]
    if np.linalg.norm(delta) < 1e-6:
        return unavailable('Plane centres coincide.')
    coordinates = np.argwhere(mask)
    if not len(coordinates):
        return unavailable('No lumen in the reference phase.')
    points = coordinates*spacing
    keep = np.ones(len(points), bool)
    normals = []
    for i, plane in enumerate(planes):
        n = np.asarray(plane.normal, float)/np.linalg.norm(plane.normal)
        direction = delta if i == 0 else -delta
        if np.dot(n, direction) < 0:
            n = -n
        if abs(np.dot(n, delta)) < .05*np.linalg.norm(delta):
            return unavailable('Planes do not define two transverse lumen cuts.')
        normals.append(n)
        keep &= (points-centers[i])@n >= -.6*float(np.max(spacing))
    coordinates = coordinates[keep]
    if not len(coordinates):
        return unavailable('No segmented lumen lies between the plane cuts.')
    lower, upper = coordinates.min(axis=0)-1, coordinates.max(axis=0)+2
    shape = tuple(upper-lower)
    if np.prod(shape) > 16_000_000:
        return unavailable('Local lumen crop is too large; move the planes closer.')
    local = np.zeros(shape, bool)
    local[tuple((coordinates-lower).T)] = True
    components, _ = label(local, structure=np.ones((3, 3, 3)))
    from matplotlib.path import Path as Polygon
    points = coordinates*spacing
    distances, nearest = [], []
    for i, plane in enumerate(planes):
        operations = plane.roi_edit_operations.get(str(phase), [])
        polygons = [op.get('polygon', []) for op in operations if op.get('mode') == 'replace']
        polygon = polygons[-1] if polygons else plane.roi_polygon_uv_mm
        candidates = np.arange(len(points))
        if len(polygon) >= 3:
            n = np.asarray(plane.normal, float)/np.linalg.norm(plane.normal)
            u = np.cross(np.eye(3)[np.argmin(np.abs(n))], n); u /= np.linalg.norm(u)
            v = np.cross(n, u)
            uv = np.column_stack(((points-centers[i])@u, (points-centers[i])@v))
            # A voxel cell may intersect the ROI even if its centre lies just
            # outside the cut. The half-diagonal covers that subvoxel margin.
            candidates = np.flatnonzero(Polygon(np.asarray(polygon)).contains_points(
                uv, radius=float(np.linalg.norm(spacing))))
            if not len(candidates):
                return unavailable('A selected ROI does not intersect the cropped lumen.')
        distance, index = cKDTree(points[candidates]).query(centers[i])
        distances.append(float(distance)); nearest.append(int(candidates[index]))
    distances = np.asarray(distances)
    # An off-centre plane may still cut a wide vessel; allow the local ROI size.
    radii = []
    for plane in planes:
        ops = plane.roi_edit_operations.get(str(phase), [])
        polygons = [op.get('polygon', []) for op in ops if op.get('mode') == 'replace']
        polygon = polygons[-1] if polygons else plane.roi_polygon_uv_mm
        radii.append(max(3.*np.max(spacing), np.max(np.linalg.norm(polygon, axis=1)) if len(polygon) else 0.))
    if np.any(distances > radii):
        return unavailable('A plane does not intersect the cropped lumen.')
    ids = [int(components[tuple(coordinates[j]-lower)]) for j in nearest]
    if ids[0] != ids[1] or ids[0] == 0:
        return unavailable('Plane cuts belong to disconnected lumen components.')
    check_cancelled()
    skeleton = skeletonize(components == ids[0], method='lee')
    nodes = np.argwhere(skeleton)
    if len(nodes) < 2:
        # Lee thinning can erase an even-width tube entirely. Resolve its
        # distance ridge as a local medial path, with physical wall distances.
        from skimage.graph import route_through_array
        lumen = components == ids[0]
        wall_distance = distance_transform_edt(lumen, sampling=spacing)
        cost = np.full(lumen.shape, np.inf)
        cost[lumen] = 1./np.maximum(wall_distance[lumen], .01)**2
        seed = [tuple(coordinates[j]-lower) for j in nearest]
        try:
            route, _ = route_through_array(cost, seed[0], seed[1], fully_connected=True)
        except ValueError:
            return unavailable('The cropped lumen has no resolved centreline.')
        nodes = np.asarray(route, int)
        result['distance_method'] = 'local_cropped_lumen_distance_ridge'
        if len(nodes) < 2:
            return unavailable('The cropped lumen has no resolved centreline.')
    world = (nodes+lower)*spacing
    start, end = cKDTree(world).query(centers)[1]
    if start == end:
        return unavailable('Plane separation is below the resolved skeleton length.')
    indices = {tuple(p): i for i, p in enumerate(nodes)}
    neighbours = [(np.array(d), float(np.linalg.norm(np.array(d)*spacing)))
                  for d in product((-1, 0, 1), repeat=3) if any(d)]
    costs = np.full(len(nodes), np.inf)
    previous = np.full(len(nodes), -1, int)
    costs[start] = 0
    queue = [(0., int(start))]
    while queue:
        cost, i = heappop(queue)
        if cost != costs[i]:
            continue
        if i == end:
            break
        if i % 256 == 0:
            check_cancelled()
        for offset, weight in neighbours:
            j = indices.get(tuple(nodes[i]+offset))
            if j is not None and cost+weight < costs[j]:
                costs[j], previous[j] = cost+weight, i
                heappush(queue, (cost+weight, j))
    if not np.isfinite(costs[end]):
        return unavailable('The local skeleton does not connect both plane cuts.')
    order = [int(end)]
    while order[-1] != start:
        order.append(int(previous[order[-1]]))
    path = world[order[::-1]]
    if len(path) >= 5:
        path = gaussian_filter1d(path, .8, axis=0, mode='nearest')
    # The voxel halo preserves connectivity at an oblique cut; do not count
    # its small out-of-slab tail as a round trip to the exact plane.
    inside = np.ones(len(path), bool)
    for center, normal in zip(centers, normals):
        inside &= (path-center)@normal >= 0
    retained = np.flatnonzero(inside)
    if len(retained) < 2:
        return unavailable('Plane separation is below the resolved centreline length.')
    path = path[retained[0]:retained[-1]+1]
    # Skeletonization shortens flat caps. Extend the local endpoint tangents
    # to the exact plane cuts rather than reporting voxel-centre separation.
    ends = []
    for i in (0, 1):
        endpoint, inside = (path[0], path[min(3, len(path)-1)]) if i == 0 else (path[-1], path[max(0, len(path)-4)])
        tangent = endpoint-inside
        denominator = float(np.dot(tangent, normals[i]))
        if abs(denominator) < 1e-8:
            return unavailable('A centreline endpoint is tangent to its plane.')
        intersection = endpoint+tangent*(np.dot(centers[i]-endpoint, normals[i])/denominator)
        if np.linalg.norm(intersection-endpoint) > radii[i]*2:
            return unavailable('The skeleton endpoint is too far from its plane cut.')
        ends.append(intersection)
    path = np.vstack((ends[0], path, ends[1]))
    result.update(centerline_distance_mm=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                  centerline_points_mm=path.tolist(), distance_phase=int(phase))
    return result
