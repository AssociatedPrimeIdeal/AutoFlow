"""Display conversions; quantitative pressure fields and saved limits stay in SI."""

import numpy as np

PG_DISPLAY_UNIT = 'kPa/m'
PG_DISPLAY_SCALE = 1e-3


def pressure_gradient_display(values):
    return np.asarray(values) * PG_DISPLAY_SCALE


def pressure_gradient_display_limits(limits):
    return None if limits is None else tuple(float(value)*PG_DISPLAY_SCALE for value in limits)


def pressure_gradient_legend_mapper(mapper):
    """Scale only the legend's numbers, retaining the actor's SI colour mapping."""
    import pyvista as pv
    lookup = pv.LookupTable()
    lookup.DeepCopy(mapper.lookup_table)
    limits = pressure_gradient_display_limits(mapper.scalar_range)
    lookup.scalar_range = limits
    legend = pv.DataSetMapper()
    legend.lookup_table = lookup
    legend.scalar_range = limits
    return legend
