"""The retained 24-input analytic matrix used by the regression suites."""
import json
from pathlib import Path
from .analytic_phantoms import RESOLUTIONS, SHAPES, create_analytic_phantom, save_analytic_phantom
from .dynamic_lumen_phantom import create_dynamic_lumen_phantom

REGRESSION_CASES = tuple(
    f'{spec.name}_{"x".join(f"{v:g}" for v in spacing)}mm'
    for spec in SHAPES for spacing in RESOLUTIONS
)

SMOKE_CASES = (
    "circle_1x1x1mm", "circle_3x3x3mm", "circle_1x2x3mm",
    "ellipse_oblique_1x1x1mm", "annulus_1x1x1mm", "womersley_1x1x1mm",
)


def generate_regression_matrix(directory, *, reuse=False, smoke=False, include_dynamic=False):
    """Write the rigid-tube matrix, optionally with the moving-wall benchmark."""
    cases = SMOKE_CASES if smoke else REGRESSION_CASES
    schema = 'autoflow.regression_phantoms.v4'
    if include_dynamic:
        cases = (*cases, 'dynamic-lumen')
        schema = 'autoflow.regression_phantoms.v5'
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory/'manifest.json'
    if reuse and manifest.is_file():
        saved = json.loads(manifest.read_text())
        if (saved.get('schema') == schema
                and [Path(row['file']).stem for row in saved.get('cases', [])] == list(cases)
                and all((directory/row['file']).is_file() for row in saved['cases'])):
            return saved['cases']
        raise ValueError('Existing analytic matrix is incomplete or outdated; use a new output directory')
    records = []
    for spec in SHAPES:
        for spacing in RESOLUTIONS:
            stem = f'{spec.name}_{"x".join(f"{v:g}" for v in spacing)}mm'
            if stem not in cases:
                continue
            data = create_analytic_phantom(spec, spacing)
            path = save_analytic_phantom(directory/(stem+'.h5'), data)
            records.append(dict(file=path.name, name=spec.name, spacing_mm=list(spacing),
                                shape=list(data['flow'].shape), truth_type=data['parameters']['truth_type'],
                                primary_reference=data['parameters']['primary_reference']))
    if include_dynamic:
        data = create_dynamic_lumen_phantom()
        path = save_analytic_phantom(directory/'dynamic-lumen.h5', data)
        records.append(dict(file=path.name, name='dynamic-lumen', spacing_mm=data['resolution'].tolist(),
                            shape=list(data['flow'].shape), truth_type=data['parameters']['truth_type'],
                            primary_reference=data['parameters']['primary_reference']))
    manifest.write_text(json.dumps(dict(schema=schema,
                                       data_count=len(records), cases=records), indent=2))
    return records
