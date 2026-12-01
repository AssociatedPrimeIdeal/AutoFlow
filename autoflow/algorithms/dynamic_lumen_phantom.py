"""Prescribed moving-wall Newtonian tube used by the two-plane benchmark."""
import numpy as np


def create_dynamic_lumen_phantom():
    """Return the 1 mm, 20-phase benchmark in the analytic phantom H5 schema."""
    period_s, density, viscosity = 0.8, 1060.0, 0.004
    times = np.arange(20) * period_s / 20
    omega = 2 * np.pi / period_s
    phase = omega * times
    radius = 0.005 * (1 + 0.16 * np.sin(phase))
    radial_wall_speed = 0.005 * 0.16 * omega * np.cos(phase)
    dilation = radial_wall_speed / radius
    dilation_rate = -0.005 * 0.16 * omega**2 * np.sin(phase) / radius - dilation**2

    # In cylindrical coordinates u_r = a*r and u_z = b + d*r² - 2*a*z.
    # The axial strain balances the radial dilation at every instant.
    curvature = -0.35 / 0.005**2
    axial_speed = -curvature * radius**2 + 0.055 * np.sin(phase + 0.4)
    axial_acceleration = (-2 * curvature * radius * radial_wall_speed
                          + 0.055 * omega * np.cos(phase + 0.4))
    pressure_r2 = -density * (dilation_rate + dilation**2) / 2
    pressure_z = 4 * viscosity * curvature - density * (axial_acceleration - 2 * dilation * axial_speed)
    pressure_z2 = -density * (4 * dilation**2 - 2 * dilation_rate) / 2

    transverse_m = np.arange(-10, 11) * 0.001
    axial_m = np.arange(25) * 0.001
    x = transverse_m[:, None, None, None]
    y = transverse_m[None, :, None, None]
    z = axial_m[None, None, :, None]
    radius_squared = x*x + y*y
    pressure = pressure_r2 * radius_squared + pressure_z * z + pressure_z2 * z*z
    lumen = np.broadcast_to(radius_squared <= radius**2, pressure.shape)
    flow = np.stack(np.broadcast_arrays(dilation*x, dilation*y,
                                        axial_speed + curvature*radius_squared - 2*dilation*z), axis=-1)
    gradient = np.stack(np.broadcast_arrays(2*pressure_r2*x, 2*pressure_r2*y,
                                            pressure_z + 2*pressure_z2*z), axis=-1)

    cuts = np.array([0.004, 0.020])[:, None]
    length = cuts[1, 0] - cuts[0, 0]
    area = np.pi * radius**2
    flowrate = area * (axial_speed + curvature*radius**2/2 - 2*dilation*cuts)
    mean_pressure = pressure_r2*radius**2/2 + pressure_z*cuts + pressure_z2*cuts**2
    truth = dict(
        times_s=times, radius_mm=radius*1000, wall_radial_velocity_m_s=radial_wall_speed,
        plane_centers_world_mm=np.array([[0., 0., 4.], [0., 0., 20.]]),
        centerline_world_mm=np.column_stack((np.zeros((len(axial_m), 2)), axial_m*1000)),
        plane_area_mm2=np.broadcast_to(area*1e6, flowrate.shape), plane_flowrate_ml_s=flowrate*1e6,
        volume_between_cuts_ml=area*length*1e6,
        storage_rate_ml_s=2*np.pi*radius*radial_wall_speed*length*1e6,
        wall_axial_velocity_at_planes_m_s=(axial_speed + curvature*radius**2 - 2*dilation*cuts).T,
        wall_axial_shear_on_fluid_pa=2*viscosity*curvature*radius,
        pressure_pa=np.where(lumen, pressure, np.nan).astype(np.float32),
        pressure_gradient_pa_m=np.where(lumen[..., None], gradient, np.nan).astype(np.float32),
        plane_mean_pressure_pa=mean_pressure, plane_pressure_difference_pa=mean_pressure[0]-mean_pressure[1],
    )
    return dict(mag=np.where(lumen, 1000., 100.).astype(np.float32),
                flow=np.where(lumen[..., None], flow*100, 0.).astype(np.float32),
                segmentation=lumen.astype(np.int16), origin=np.array([-10., -10., 0.]),
                resolution=np.ones(3), rr=period_s*1000, venc=150., phase_corrected=True, truth=truth,
                parameters=dict(name='dynamic-lumen', truth_type='analytic_prescribed_moving_wall',
                                primary_reference='continuous_analytic', rho_kg_m3=density,
                                mu_pa_s=viscosity, period_s=period_s, direction='A minus B; both normals +z',
                                wall_shear_convention='axial fluid traction for outward radial normal'))
