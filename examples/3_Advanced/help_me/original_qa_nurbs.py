"""NURBS current basis scaled to recover the original voxel basis on affine boxes."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from types import SimpleNamespace
from pathlib import Path

from minimal_loop import MU0, _gauss, _mapped, basis, piola
from loop_quadrature import (DEFAULT_LOOP_POINTS, loop_quadrature_metadata,
                             periodic_target_loop)
from simsopt.solve import relax_and_split_minres


def physical_basis_scales(geometry, bounds, order=3):
    """Return five Piola column scales with A/m² coefficients.

    The first three are mean opposite-face areas divided by the reference
    face area four. The two linear scales are V/(8*cuberoot(V)). On an
    affine rectangular voxel these reproduce its original five Cartesian
    polynomial basis functions exactly.
    """
    if order < 1:
        raise ValueError('Quadrature order must be positive')
    parent, weights = _gauss(order)
    _, jacobian = _mapped(geometry, bounds, parent)
    volume = float(np.dot(np.linalg.det(jacobian), weights))
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError('Cell volume must be positive')
    nodes, node_weights = np.polynomial.legendre.leggauss(order)
    face_weights = np.outer(node_weights, node_weights).ravel()
    face_areas = []
    for axis in range(3):
        other = [index for index in range(3) if index != axis]
        transverse = np.stack(np.meshgrid(nodes, nodes, indexing='ij'),
                              axis=-1).reshape(-1, 2)
        pair = []
        for coordinate in (-1., 1.):
            face = np.empty((len(transverse), 3))
            face[:, axis] = coordinate
            face[:, other] = transverse
            _, face_jacobian = _mapped(geometry, bounds, face)
            area_vector = np.cross(face_jacobian[:, :, other[0]],
                                   face_jacobian[:, :, other[1]])
            pair.append(np.dot(np.linalg.norm(area_vector, axis=1), face_weights))
        face_areas.append(sum(pair) / 2.)
    linear_scale = volume / (8. * np.cbrt(volume))
    return np.array([area / 4. for area in face_areas]
                    + [linear_scale, linear_scale])


def mapped_voxel_basis(geometry, bounds, parent, scales=None):
    """Map five reference currents and recover the voxel coefficient scale."""
    if scales is None:
        scales = physical_basis_scales(geometry, bounds)
    scales = np.asarray(scales, float)
    if scales.shape != (5,) or np.any(scales <= 0):
        raise ValueError('Five positive basis scales are required')
    _, jacobian = _mapped(geometry, bounds, np.asarray(parent, float))
    return piola(basis(parent), jacobian) * scales[None, :, None]


def make_solver_view(B, I, C, Phi, target_current_A=5e5, nfp=2,
                     magnetic_rhs=None, loop_background=0.):
    """Expose mapped QA matrices through the original voxel solver interface."""
    B = np.asarray(B, float)
    I = np.asarray(I, float).reshape(-1)
    Phi = np.asarray(Phi, float)
    C = sparse.csc_matrix(C)
    if (Phi.ndim != 4 or Phi.shape[0] != 5 or Phi.shape[-1] != 3
            or B.ndim != 2 or B.shape[1] != 5 * Phi.shape[1]
            or I.shape != (B.shape[1],) or C.shape[1] != B.shape[1]
            or target_current_A < 0 or nfp < 1):
        raise ValueError('Inconsistent five-basis solver matrices')
    if magnetic_rhs is None:
        magnetic_rhs = np.zeros(B.shape[0])
    magnetic_rhs = np.asarray(magnetic_rhs, float).reshape(-1)
    if magnetic_rhs.shape != (B.shape[0],):
        raise ValueError('Magnetic right-hand side has wrong shape')
    return SimpleNamespace(
        N_grid=Phi.shape[1], n_functions=5,
        plasma_boundary=SimpleNamespace(nfp=nfp),
        B_matrix=B, b_rhs=magnetic_rhs,
        Itarget_matrix=I, Itarget_rhs=np.array([MU0 * target_current_A
                                                + loop_background]),
        C=C, Phi=Phi)


def assemble_mapped_qa(geometry, shape, spans=None, n_observation=32,
                       quadrature_order=3, loop_points=DEFAULT_LOOP_POINTS):
    """Assemble mapped QA currents for the unchanged voxel MINRES solver."""
    from minimal_loop import (_cells, _constraints, _response, _sources,
                              _surface, load_qa_geometry)

    _, bounds = _cells(shape, spans)
    scales = np.stack([physical_basis_scales(geometry, box,
                                             order=quadrature_order)
                       for box in bounds])
    # Weight each cell's coefficients by sqrt(V/<V>) so that the Tikhonov,
    # relax-and-split and group-L0 terms all measure int |J|^2 dV, which is
    # independent of the (strongly non-uniform) knot-span sizes. On a
    # uniform voxel grid this is a constant factor, i.e. the original method.
    # scales[:, 3] = V^(2/3)/8, so V = (8 scales[:, 3])^(3/2).
    volumes = (8. * scales[:, 3]) ** 1.5
    scales = scales / np.sqrt(volumes / volumes.mean())[:, None]
    sources, weighted_ma_basis, items = _sources(
        geometry, shape, order=quadrature_order, spans=spans)
    # _sources uses 1e6 for MA coefficients. The original solver's five
    # coefficients are instead physical current-density amplitudes in A/m².
    weighted_basis = weighted_ma_basis * (scales[:, None, :, None] / 1e6)
    Phi = (np.stack([item['basis'] for item in items])
           * scales[:, None, :, None]).transpose(2, 0, 1, 3)
    surface = _surface(n_observation)
    points = surface.gamma().reshape(-1, 3)
    normals = surface.unitnormal().reshape(-1, 3)
    B = _response(points, normals, sources, weighted_basis,
                  surface.nfp, surface.stellsym)
    area_weight = np.sqrt(np.linalg.norm(surface.normal(), axis=2).ravel()
                          / len(points))
    B *= area_weight[:, None]
    loop = periodic_target_loop(load_qa_geometry()[1], loop_points)
    I = _response(loop.gamma().reshape(-1, 3),
                  loop.gammadash().reshape(-1, 3),
                  sources, weighted_basis, surface.nfp,
                  surface.stellsym).mean(axis=0)
    reference_constraints = sparse.csc_matrix(_constraints(shape))
    C = reference_constraints @ sparse.diags(scales.ravel())
    view = make_solver_view(B, I, C, Phi, nfp=surface.nfp)
    view.loop_quadrature = loop_quadrature_metadata(loop_points)
    details = {'shape': tuple(shape), 'bounds': bounds, 'scales': scales,
               'items': items, 'geometry': geometry, 'sources': sources,
               'weighted_basis': weighted_basis,
               'loop_quadrature': view.loop_quadrature.copy()}
    return view, details


def run_original_solver(view, output_dir, dense_max_iter=5000,
                        sparse_max_iter=20, rs_max_iter=20,
                        thresholds=None, nu=1e4):
    """Run the two-call QA schedule through the repository solver.

    ``nu`` weights the relax-and-split coupling ||alpha - w||^2 / nu. At the
    original voxel value nu=100 the coupling dominates the B.n and target
    current terms on this shell, so alpha follows the hard-thresholded w and
    the poloidal current loops are cut instead of rerouted.
    """
    if thresholds is None:
        thresholds = np.linspace(1e4, 2e6, 10)
    thresholds = np.asarray(thresholds, float).reshape(-1)
    if (len(thresholds) == 0 or np.any(thresholds <= 0)
            or np.any(np.diff(thresholds) < 0)):
        raise ValueError('Thresholds must be positive and increasing')
    output_dir = Path(output_dir)
    dense_dir = output_dir / 'dense'
    sparse_dir = output_dir / 'sparse'
    dense_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    dense = relax_and_split_minres(
        view, OUT_DIR=str(dense_dir) + '/', kappa=1e-3, sigma=1.,
        nu=1e100, l0_thresholds=[0.], max_iter=dense_max_iter,
        rs_max_iter=1, precondition=True)
    baseline = dense['alpha_opt'].copy()
    relax_and_split_minres(
        view, OUT_DIR=str(sparse_dir) + '/', kappa=1e-3, sigma=1.,
        alpha0=baseline, nu=nu, l0_thresholds=thresholds,
        max_iter=sparse_max_iter, rs_max_iter=rs_max_iter,
        precondition=True)
    alpha = np.asarray(view.alphas).copy()
    proxy = np.asarray(view.w).copy()
    C = view.C
    ncell = view.N_grid
    report = {
        'objective': 'original voxel QA',
        'solver': 'original preconditioned MINRES relax_and_split_minres',
        'loop_quadrature': getattr(view, 'loop_quadrature', None),
        'kappa': 1e-3, 'sigma': 1., 'nu_sparse': nu,
        'thresholds_A_m2': thresholds.tolist(),
        'dense_max_iter': dense_max_iter,
        'sparse_max_iter': sparse_max_iter,
        'rs_max_iter': rs_max_iter,
        'n_cells': ncell,
        'baseline_constraint_max': float(np.max(np.abs(C @ baseline))),
        'baseline_target_current_A': float(view.Itarget_matrix @ baseline / MU0),
        'baseline_weighted_magnetic_loss': float(np.linalg.norm(
            view.B_matrix @ baseline - view.b_rhs) ** 2),
        'sparse_proxy_active_cells': int(np.count_nonzero(
            np.linalg.norm(proxy.reshape(ncell, 5), axis=1))),
        'alpha_constraint_max': float(np.max(np.abs(C @ alpha))),
        'proxy_constraint_max': float(np.max(np.abs(C @ proxy))),
        'alpha_target_current_A': float(view.Itarget_matrix @ alpha / MU0),
        'proxy_target_current_A': float(view.Itarget_matrix @ proxy / MU0),
        'alpha_weighted_magnetic_loss': float(np.linalg.norm(
            view.B_matrix @ alpha - view.b_rhs) ** 2),
        'proxy_weighted_magnetic_loss': float(np.linalg.norm(
            view.B_matrix @ proxy - view.b_rhs) ** 2),
    }
    return report, {'baseline_alpha_A_m2': baseline,
                    'alpha_A_m2': alpha, 'proxy_A_m2': proxy}


def write_solver_vtu(view, details, path):
    """Write one point VTU with separate conserved and sparse-proxy currents."""
    from pyevtk.hl import pointsToVTK
    from minimal_loop import _copies

    base_points = np.asarray(details['sources'], float)
    J = np.asarray(view.J, float)
    J_proxy = np.asarray(view.J_sparse, float)
    if (base_points.ndim != 3 or base_points.shape != J.shape
            or J_proxy.shape != J.shape or base_points.shape[2] != 3):
        raise ValueError('Current samples must match mapped source points')
    ncell, qcount, _ = base_points.shape
    proxy_active = (np.linalg.norm(view.w.reshape(ncell, 5), axis=1) > 0)
    locations = []
    physical = []
    proxy = []
    for point_map, current_map in _copies(view.plasma_boundary.nfp, True):
        locations.append(base_points.reshape(-1, 3) @ point_map.T)
        physical.append(J.reshape(-1, 3) @ current_map.T)
        proxy.append(J_proxy.reshape(-1, 3) @ current_map.T)
    locations = np.concatenate(locations)
    physical = np.concatenate(physical)
    proxy = np.concatenate(proxy)
    data = {
        'J_alpha_A_m2': tuple(np.ascontiguousarray(physical[:, axis])
                              for axis in range(3)),
        'J_proxy_A_m2': tuple(np.ascontiguousarray(proxy[:, axis])
                              for axis in range(3)),
        'proxy_active': np.tile(np.repeat(proxy_active.astype(np.uint8), qcount),
                                2 * view.plasma_boundary.nfp),
        'cell_id': np.tile(np.repeat(np.arange(ncell, dtype=np.int32), qcount),
                           2 * view.plasma_boundary.nfp),
    }
    result = pointsToVTK(str(Path(path).with_suffix('')),
                         *[np.ascontiguousarray(locations[:, axis])
                           for axis in range(3)], data=data)
    return Path(result)


def main():
    """Run the original QA solver on the selected NURBS shell."""
    import argparse
    import json
    from knot_span_loop import load_knot_mesh
    from minimal_loop import _response, _surface

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers', type=int, choices=(1, 4), default=4)
    parser.add_argument('--n-observation', type=int, default=32)
    parser.add_argument('--n-validation', type=int, default=36)
    parser.add_argument('--quadrature-order', type=int, default=3)
    parser.add_argument('--loop-points', type=int, default=DEFAULT_LOOP_POINTS)
    parser.add_argument('--dense-max-iter', type=int, default=5000)
    parser.add_argument('--sparse-max-iter', type=int, default=20)
    parser.add_argument('--rs-max-iter', type=int, default=20)
    parser.add_argument('--nu', type=float, default=1e4)
    parser.add_argument('--thresholds', type=float, nargs='+',
                        default=np.linspace(1e4, 2e6, 10).tolist())
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).with_name('original_qa_nurbs_results.json'))
    args = parser.parse_args()
    if (args.n_observation < 2 or args.n_validation < 2
            or args.quadrature_order < 1 or args.dense_max_iter < 1
            or args.sparse_max_iter < 1 or args.rs_max_iter < 1 or args.loop_points < 4):
        parser.error('Grid and iteration counts must be positive')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f'Assembling QA NURBS {args.layers}-layer geometry...', flush=True)
    geometry, shape, spans = load_knot_mesh(args.layers)
    view, details = assemble_mapped_qa(
        geometry, shape, spans, args.n_observation, args.quadrature_order,
        args.loop_points)
    print(f'Running original MINRES solver on {view.N_grid} cells...', flush=True)
    report, arrays = run_original_solver(
        view, args.output.parent / 'original_qa_minres_logs',
        dense_max_iter=args.dense_max_iter,
        sparse_max_iter=args.sparse_max_iter,
        rs_max_iter=args.rs_max_iter, thresholds=args.thresholds,
        nu=args.nu)
    validation = _surface(args.n_validation)
    Bcheck = _response(validation.gamma().reshape(-1, 3),
                       validation.unitnormal().reshape(-1, 3),
                       details['sources'], details['weighted_basis'],
                       validation.nfp, validation.stellsym)
    report.update({
        'shape': list(shape),
        'shell_inner_offset_m': .275,
        'shell_thickness_m': .145,
        'n_observation_half_period': args.n_observation,
        'n_validation_half_period': args.n_validation,
        'quadrature_order': args.quadrature_order,
        'alpha_Bn_RMS_validation_T': float(np.sqrt(np.mean(
            (Bcheck @ arrays['alpha_A_m2']) ** 2))),
        'baseline_Bn_RMS_validation_T': float(np.sqrt(np.mean(
            (Bcheck @ arrays['baseline_alpha_A_m2']) ** 2))),
        'proxy_Bn_RMS_validation_T': float(np.sqrt(np.mean(
            (Bcheck @ arrays['proxy_A_m2']) ** 2))),
    })
    vtu_path = write_solver_vtu(
        view, details, args.output.with_name('qa_iga_original_solver_samples.vtu'))
    report['vtu'] = str(vtu_path)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output.with_suffix('.npz'), **arrays)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
