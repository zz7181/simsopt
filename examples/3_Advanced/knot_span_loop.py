"""Non-sparse five-current-basis QA solves on actual NURBS knot spans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from minimal_loop import HERE, NurbsMap, load_qa_geometry, solve_toy


def load_knot_mesh(thickness_layers=1):
    """Return oriented geometry and its three sets of nonzero knot spans."""
    original, _, _, _ = load_qa_geometry()
    if thickness_layers == 1:
        geometry = original
    elif thickness_layers == 4:
        from de_rham_nurbs_physical.kernels import m3_iga_mesh
        geometry = NurbsMap(m3_iga_mesh.analysis_volume)
    else:
        raise ValueError('thickness_layers must be 1 or 4')
    spans = []
    for axis, knots in enumerate(geometry.knots):
        unique = np.unique(knots)
        intervals = np.column_stack((unique[:-1], unique[1:]))
        intervals = intervals[np.diff(unique) > 32 * np.finfo(float).eps]
        if axis == 0 and geometry.flip_u:
            intervals = np.column_stack((1. - intervals[::-1, 1],
                                         1. - intervals[::-1, 0]))
        spans.append(intervals)
    shape = tuple(len(axis) for axis in spans)
    return geometry, shape, tuple(spans)


def solve_knot_span(thickness_layers=1, n_observation=12, n_validation=24):
    geometry, shape, spans = load_knot_mesh(thickness_layers)
    result = solve_toy(shape, n_observation, n_validation, geometry=geometry,
                       spans=spans)
    result['thickness_layers'] = thickness_layers
    result['mesh'] = 'nonzero NURBS knot spans'
    return result


def run():
    reports = {}
    solutions = {}
    for layers in (1, 4):
        result = solve_knot_span(layers)
        key = f'w{layers}'
        solutions[f'{key}_alpha_MA'] = result.pop('alpha_MA')
        reports[key] = result
    report = {
        'case': 'LandremanPaul2021_QA',
        'shell_offset_m': .275,
        'shell_thickness_m': .145,
        'field_basis_per_cell': 5,
        'observation_grid_half_period': [12, 12],
        'validation_grid_half_period': [24, 24],
        'target_current_A': 5e5,
        'sparsity': 'none',
        'solutions': reports,
    }
    return report, solutions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'knot_span_results.json')
    args = parser.parse_args()
    report, solutions = run()
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    np.savez_compressed(args.output.with_suffix('.npz'), **solutions)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
