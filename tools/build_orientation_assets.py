"""Rebuild the bundled VTP markers; models use patient LR/AP/FH coordinates."""

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkPropAssembly
from pathlib import Path
from vtkmodules.vtkFiltersCore import vtkAppendPolyData


def painted_body(add, center, radii, coat, cream, badge_x, badge_z, badge_scale, *, pear=False):
    """Colour one continuous ellipsoid. The belly and heart share its silhouette."""
    mesh = pv.Sphere(radius=1., theta_resolution=112, phi_resolution=80)
    x, y, z = mesh.points.T.copy()
    if pear:
        weight = np.clip((1 - (x / .79)**2 - ((z + .46) / .43)**2) * 18, 0, 1)
        mesh.points[:, :2] *= _milk_profile(z)[:, None]
    else:
        weight = np.clip((.98 - (x / .83)**2 - ((z + .12) / .89)**2) * 16, 0, 1)
    weight[y >= 0] = 0
    base, patch = (np.array(pv.Color(c).int_rgb) for c in (coat, cream))
    rgb = base + weight[:, None] * (patch - base)
    mesh.points = mesh.points * np.asarray(radii) + np.asarray(center)
    mesh.point_data["RGB"] = np.rint(rgb).astype(np.uint8)
    mesh.compute_normals(inplace=True)
    add(mesh, coat)
    # Subdivide the badge radially so its interior follows the curved chest too.
    t = np.linspace(0, 2*np.pi, 80, endpoint=False)
    outline = np.c_[np.sin(t)**3, (13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t))/16]
    rings = np.linspace(0, 1, 8)[1:, None, None] * outline * badge_scale
    xz = np.vstack(([0., 0.], rings.reshape(-1, 2))) + [badge_x, badge_z]
    def front(x_coord, z_coord):
        level = (z_coord - center[2]) / radii[2]
        profile = _milk_profile(level) if pear else 1.
        depth = 1 - (level**2 + ((x_coord-center[0])/(radii[0]*profile))**2)
        return center[1] - radii[1]*profile*np.sqrt(np.maximum(depth, 0)) - .003

    points = np.c_[xz[:, 0], front(xz[:, 0], xz[:, 1]), xz[:, 1]]
    ids = 1 + np.arange(rings.shape[0]*len(t)).reshape(-1, len(t))
    faces = []
    for i in range(len(t)):
        j = (i+1) % len(t)
        faces.extend((3, 0, ids[0,i], ids[0,j]))
        for inner, outer in zip(ids[:-1], ids[1:]):
            faces.extend((4, inner[i], outer[i], outer[j], inner[j]))
    heart = pv.PolyData(points, faces)
    add(heart, "#ec5866")


def anatomical_marker(signs):
    """Penguin in LR/AP/FH axes, with a heart on the patient's left/front."""
    assembly = vtkPropAssembly()

    def add(mesh, color):
        actor = pv.Actor(mapper=pv.DataSetMapper(dataset=mesh))
        actor.GetProperty().SetColor(pv.Color(color).float_rgb)
        actor.GetProperty().SetAmbient(.35)
        actor.GetProperty().SetDiffuse(.65)
        actor.GetProperty().SetSpecular(.04)
        actor.GetProperty().SetInterpolationToPhong()
        actor.SetScale(*map(float, signs))
        assembly.AddPart(actor)

    def ellipsoid(center, radii, color, tilt=0):
        mesh = pv.Sphere(theta_resolution=24, phi_resolution=20)
        mesh.points *= 2*np.asarray(radii)
        mesh.points += np.asarray(center)
        if tilt:
            mesh.rotate_y(tilt, point=center, inplace=True)
        mesh.compute_normals(inplace=True)
        add(mesh, color)

    charcoal, flipper = "#2d3741", "#26313b"
    ivory, yellow, red = "#f4f3eb", "#f6cf36", "#e64852"
    # Broad, overlapping head/body volumes make one short, rounded silhouette.
    painted_body(add, (0, .02, -.30), (.79, .62, .78), charcoal, ivory, -.27, -.35, .15)
    ellipsoid((0, 0, .45), (.73, .47, .70), charcoal)
    # The belly, projecting beak and forward feet identify the anterior side.
    # A small rear tail keeps the posterior silhouette distinct in profile.
    ellipsoid((0, .48, -.72), (.23, .28, .14), flipper)
    for side in (-1, 1):
        ellipsoid((side*.77, .02, -.10), (.14, .16, .32), flipper, tilt=-side*55)
        ellipsoid((side*.43, -.22, -1.00), (.27, .39, .12), yellow)
        eye_z = .64 if side < 0 else .61
        ellipsoid((side*.27, -.430, eye_z), (.195, .085, .205), ivory)
        # Small round pupils without highlights give the reference's blank stare.
        pupil_x = side*.27 + (.018 if side < 0 else -.008)
        ellipsoid((pupil_x, -.512, eye_z+.005), (.043, .024, .043), "#161d25")
    ellipsoid((0, -.535, .285), (.30, .20, .12), yellow)
    return assembly


def rabbit():
    """Round, matte rabbit in the same LR/AP/FH frame as the penguin."""
    assembly = vtkPropAssembly()

    def add(mesh, color):
        actor = pv.Actor(mapper=pv.DataSetMapper(dataset=mesh))
        actor.prop.color = color
        assembly.AddPart(actor)

    def ellipsoid(center, radii, color, tilt=0):
        mesh = pv.Sphere(theta_resolution=40, phi_resolution=32)
        mesh.points *= 2*np.asarray(radii)
        mesh.points += np.asarray(center)
        if tilt:
            mesh.rotate_y(tilt, point=center, inplace=True)
        mesh.compute_normals(inplace=True)
        add(mesh, color)

    fur, belly = '#f1e9dd', '#fff8ed'
    pink, blush, ink = '#eab7c2', '#edc5c3', '#34313c'
    # Short pear-shaped torso and a generous round head, without a long neck.
    painted_body(add, (0, .035, -.43), (.60, .47, .62), fur, belly, -.19, -.36, .105)
    ellipsoid((0, .43, -.68), (.22, .22, .22), belly)
    # Slightly splayed, rounded ears. The inner pink pieces sit on their fronts.
    for side in (-1, 1):
        z = 1.06 if side < 0 else 1.10
        tilt = side*11 if side < 0 else side*17
        ellipsoid((side*.29, .035, z), (.185, .145, .54), fur, tilt)
        ellipsoid((side*.29, -.091, z+.015), (.105, .035, .40), pink, tilt)
    ellipsoid((0, 0, .35), (.69, .47, .57), fur)
    for side in (-1, 1):
        ellipsoid((side*.59, .015, -.40), (.135, .16, .29), fur, -side*20)
        ellipsoid((side*.35, -.20, -.98), (.25, .32, .135), fur)
        # Small inset eyes and tiny highlights keep the face soft at icon sizes.
        ellipsoid((side*.24, -.438, .40), (.063, .027, .082), ink)
        ellipsoid((side*.24-.018, -.462, .425), (.016, .010, .020), '#fffdf8')
        ellipsoid((side*.39, -.397, .20), (.095, .021, .045), blush)
        ellipsoid((side*.091, -.449, .175), (.12, .038, .095), belly)
    ellipsoid((0, -.493, .235), (.054, .030, .039), '#d995a5')
    # Tiny curved mouth, no whisker clutter.
    for side in (-1, 1):
        t = np.linspace(0, 1, 20)
        x = side*.075*t
        z = .19-.045*np.sin(np.pi*t)
        mouth = pv.Spline(np.c_[x, np.full_like(x, -.491), z], 28).tube(radius=.006, n_sides=8)
        add(mouth, '#8e717b')
    return assembly


class _RoundedMarker:
    """Shared smooth primitives for the frog and baby dinosaur."""

    def __init__(self):
        self.assembly = vtkPropAssembly()

    def add(self, mesh, color):
        actor = pv.Actor(mapper=pv.DataSetMapper(dataset=mesh))
        actor.prop.color = color
        self.assembly.AddPart(actor)

    def ellipsoid(self, center, radii, color, tilt=0):
        mesh = pv.Sphere(theta_resolution=32, phi_resolution=24)
        mesh.points *= 2*np.asarray(radii)
        mesh.points += np.asarray(center)
        if tilt:
            mesh.rotate_y(tilt, point=center, inplace=True)
        mesh.compute_normals(inplace=True)
        self.add(mesh, color)

def frog():
    """The original green frog, with cream belly and a patient-left heart."""
    model = _RoundedMarker()
    ellipsoid = model.ellipsoid
    green, cream = '#a9d99c', '#fff6df'
    painted_body(model.add, (0, .04, -.32), (.65, .48, .67), green, cream, -.23, -.33, .115)
    ellipsoid((0, -.03, .40), (.83, .48, .48), green)
    for side in (-1, 1):
        ellipsoid((side*.47, -.02, .82), (.29, .29, .30), green)
        ellipsoid((side*.47, -.267, .85), (.205, .071, .21), cream)
        ellipsoid((side*.47, -.334, .86), (.072, .027, .105), '#25392f')
        ellipsoid((side*.49-.02, -.357, .90), (.023, .012, .032), '#ffffff')
        ellipsoid((side*.59, -.415, .29), (.15, .04, .075), '#edb5b0')
        ellipsoid((side*.61, -.01, -.39), (.14, .16, .35), green, -side*24)
        ellipsoid((side*.48, -.18, -.91), (.31, .38, .14), green)
        for offset in (-.13, 0, .13):
            ellipsoid((side*.48+offset, -.47, -.92), (.085, .15, .075), green)
    x = np.linspace(-.18, .18, 32)
    z = .20 + 1.3*x*x
    y = -.03-(.48)*np.sqrt(1-(x/.83)**2-((z-.40)/.48)**2)-.009
    smile = pv.Spline(np.c_[x, y, z], 64).tube(radius=.013, n_sides=8)
    model.add(smile, '#48624b')
    return model.assembly


def dinosaur():
    """A mint baby dinosaur with a round snout, short paws and a curved tail."""
    model = _RoundedMarker()
    ellipsoid = model.ellipsoid
    mint, snout, cream = '#9bd2b5', '#b5dfc5', '#fff2ce'
    plates, ink = '#efb995', '#2b3b38'
    # A smooth tapered tail curls to the patient's right at the rear.
    t = np.linspace(0, 1, 40)
    controls = np.array([[0, .25, -.61], [.08, .95, -.70],
                         [.70, 1.13, -.67], [1.06, 1.00, -.37]])
    centers = ((1-t[:, None])**3*controls[0]+3*(1-t[:, None])**2*t[:, None]*controls[1]
               +3*(1-t[:, None])*t[:, None]**2*controls[2]+t[:, None]**3*controls[3])
    tangent = np.gradient(centers, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    across = np.cross(tangent, [0, 0, 1])
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    upright = np.cross(across, tangent)
    theta = np.linspace(0, 2*np.pi, 32, endpoint=False)
    radii = .27*(1-t)**.85+.008
    points = (centers[:, None, :]+radii[:, None, None]*(np.cos(theta)[None, :, None]*across[:, None, :]
              +np.sin(theta)[None, :, None]*upright[:, None, :])).reshape(-1, 3)
    faces = []
    for ring in range(len(t)-1):
        for side in range(len(theta)):
            nxt = (side+1) % len(theta)
            faces.extend([4, ring*32+side, (ring+1)*32+side, (ring+1)*32+nxt, ring*32+nxt])
    faces.extend([32, *range(31, -1, -1)])
    faces.extend([32, *range((len(t)-1)*32, len(t)*32)])
    tail = pv.PolyData(points, faces).triangulate()
    tail.compute_normals(inplace=True)
    model.add(tail, mint)
    for index in (13, 23, 32):
        center = centers[index]+upright[index]*(radii[index]+.035)
        ellipsoid(center, (.095*(1-t[index])+.025, .10, .095), plates)
    painted_body(model.add, (0, .04, -.36), (.60, .49, .68), mint, cream, -.20, -.33, .10)
    # Rounded orange dorsal scales identify the back even in small views.
    for center, radii in (((0, .32, .98), (.095, .15, .14)),
                          ((0, .48, .73), (.10, .16, .14)),
                          ((0, .51, .43), (.11, .17, .14)),
                          ((0, .44, .09), (.105, .16, .14)),
                          ((0, .46, -.26), (.10, .15, .13))):
        ellipsoid(center, radii, plates)
    ellipsoid((0, 0, .47), (.69, .49, .64), mint)
    ellipsoid((0, -.437, .30), (.48, .205, .26), snout)
    for side in (-1, 1):
        ellipsoid((side*.29, -.435, .66), (.071, .029, .095), ink)
        ellipsoid((side*.29-.019, -.461, .69), (.019, .010, .025), '#fffdf6')
        ellipsoid((side*.53, -.39, .34), (.09, .025, .05), '#edc0b6')
        ellipsoid((side*.19, -.629, .39), (.025, .012, .025), '#6d9a83')
        ellipsoid((side*.58, -.045, -.22), (.135, .17, .27), mint, -side*30)
        ellipsoid((side*.33, -.22, -.99), (.27, .36, .14), mint)
        for offset in (-.11, 0, .11):
            ellipsoid((side*.33+offset, -.48, -1.015), (.059, .095, .048), cream)
    x = np.linspace(-.17, .17, 32)
    z = .155+1.25*x*x
    y = -.437-.205*np.sqrt(np.clip(1-(x/.48)**2-((z-.30)/.26)**2, 0, 1))-.009
    smile = pv.Spline(np.c_[x, y, z], 48).tube(radius=.009, n_sides=8)
    model.add(smile, '#567965')
    return model.assembly


def _milk_profile(level):
    return 1.05 - .23*level - .12*np.exp(-((level-.20)/.26)**2)


def milk_frog():
    """An upright custard-coloured frog with a continuous pear-shaped body."""
    model = _RoundedMarker()
    skin, cream, toe = '#ffdf9b', '#fff9f1', '#857765'
    painted_body(model.add, (0, 0, .16), (.72, .53, 1.18), skin, cream, -.24, -.29, .098, pear=True)
    for side in (-1, 1):
        model.ellipsoid((side*.285, -.335, .88), (.150, .100, .157), '#cbebd2')
        model.ellipsoid((side*.291, -.415, .88), (.090, .055, .096), '#26262a')
        model.ellipsoid((side*.29-.020, -.465, .916), (.025, .013, .026), '#fffefa')
        model.ellipsoid((side*.40, -.012, -.88), (.173, .208, .285), skin)
        model.ellipsoid((side*.43, -.15, -1.12), (.199, .28, .132), skin)
        for i in range(3):
            model.ellipsoid((side*(.34+i*.083), -.34, -1.15), (.058, .113, .076), toe)
        # Curve each foreleg forward and inward, following the belly.
        controls = np.array([[.49,.015,.31],[.59,-.015,.04],[.69,-.11,-.20],
                             [.65,-.31,-.31],[.53,-.49,-.40],[.44,-.51,-.44]])
        controls[:,0] *= side
        arm = pv.Spline(controls, 64)
        arm.point_data['radius'] = np.interp(np.linspace(0,1,64), [0,.22,.58,1], [.12,.125,.13,.084])
        model.add(arm.tube(scalars='radius', absolute=True, n_sides=20), skin)
        model.ellipsoid((side*.425,-.52,-.45), (.093,.075,.105), toe, -side*23)
        for i in range(3):
            model.ellipsoid((side*(.370+.016*i),-.55,-.398-.052*i), (.063,.052,.035), toe)
    x = np.linspace(-.128,.128,32)
    z = .646+.65*x*x
    level = (z-.16)/1.18
    profile = _milk_profile(level)
    y = -.53*profile*np.sqrt(1-level**2-(x/(.72*profile))**2)-.005
    model.add(pv.lines_from_points(np.c_[x,y,z]).tube(radius=.008,n_sides=8), '#986b55')
    return model.assembly


def bear():
    model = _RoundedMarker()
    fur, cream = '#bf8c66', '#ffe7c3'
    painted_body(model.add, (0, .03, -.35), (.68, .53, .72), fur, cream, -.23, -.38, .12)
    model.ellipsoid((0, 0, .43), (.67, .52, .56), fur)
    for side in (-1, 1):
        model.ellipsoid((side*.48, .01, .88), (.23, .14, .25), fur)
        model.ellipsoid((side*.48, -.09, .89), (.13, .05, .14), '#98674e')
        model.ellipsoid((side*.23, -.46, .54), (.056, .04, .068), '#382e30')
        model.ellipsoid((side*.61, 0, -.33), (.18, .21, .34), fur, -side*20)
        model.ellipsoid((side*.34, -.16, -.93), (.26, .33, .16), fur)
    model.ellipsoid((0, -.46, .31), (.26, .16, .18), cream)
    model.ellipsoid((0, -.61, .37), (.099, .06, .065), '#483634')
    model.ellipsoid((0, .49, -.61), (.17, .18, .17), fur)
    return model.assembly


def direction_marker(compass):
    model = _RoundedMarker()
    if not compass:
        model.add(pv.Cube(), '#38495d')
    for axis, (negative, positive, color) in enumerate((
            ('L', 'R', '#f4958a'), ('A', 'P', '#79cabe'), ('F', 'H', '#eaca81'))):
        for sign, letter in ((-1, negative), (1, positive)):
            normal = np.eye(3)[axis] * sign
            if compass:
                model.add(pv.Cylinder(center=normal*.48, direction=normal,
                    radius=.085, height=.96), color)
                model.add(pv.Cylinder(center=normal*.96, direction=normal,
                    radius=.31, height=.11), color)
            face = pv.Text3D(letter, height=.36 if compass else .52, depth=.012)
            # Keep letters upright on vertical faces and readable from outside.
            up = np.array([0, 0, 1]) if axis != 2 else np.array([0, -sign, 0])
            right = np.cross(up, normal)
            face.points = face.points @ np.array([right, up, normal]) + normal*(1.025 if compass else .513)
            model.add(face, '#253240' if compass else color)
    return model.assembly


def save_assembly(assembly, path):
    """One portable PolyData; preserve original part order, colours and normals."""
    meshes = []
    parts = assembly.GetParts()
    parts.InitTraversal()
    for index in range(parts.GetNumberOfItems()):
        actor = parts.GetNextProp()
        mesh = pv.wrap(actor.GetMapper().GetInput()).copy()
        mesh = mesh.triangulate()
        rgb = mesh.point_data.get("RGB")
        mesh.clear_data()
        if rgb is not None:
            mesh.point_data["RGB"] = rgb
        mesh = mesh.compute_normals(point_normals=True, cell_normals=False)
        color = np.rint(np.asarray(actor.GetProperty().GetColor())*255).astype(np.uint8)
        if "RGB" not in mesh.point_data:
            mesh.point_data["RGB"] = np.tile(color, (mesh.n_points, 1))
        meshes.append(mesh)
    append = vtkAppendPolyData()
    for mesh in meshes:
        append.AddInputData(mesh)
    append.Update()
    mesh = pv.wrap(append.GetOutput())
    mesh.field_data['autoflow_orientation_asset'] = np.array([1], dtype=np.int32)
    mesh.save(path)
    return mesh


if __name__ == '__main__':
    destination = Path(__file__).resolve().parents[1] / 'autoflow/ui/assets/orientation'
    destination.mkdir(parents=True, exist_ok=True)
    save_assembly(anatomical_marker((1, 1, 1)), destination / 'penguin.vtp')
    save_assembly(rabbit(), destination / 'rabbit.vtp')
    save_assembly(frog(), destination / 'frog.vtp')
    save_assembly(dinosaur(), destination / 'dinosaur.vtp')
    save_assembly(milk_frog(), destination / 'cream_frog.vtp')
    save_assembly(bear(), destination / 'bear.vtp')
    save_assembly(direction_marker(False), destination / 'direction_cube.vtp')
    save_assembly(direction_marker(True), destination / 'direction_compass.vtp')
