"""NURBS/IGA current shells for the QH, QI and tokamak voxel examples.

Each case rebuilds the inner/outer toroidal surfaces exactly as the deleted
``current_voxel_examples/current_voxels_{QH,QI,tokamak_nosparsity,
axisymmetric}.py`` scripts did (simsopt commit 093030a2), fits one
compatible trivariate NURBS volume between them, and solves the same
B.n + I_target + Tikhonov + group-L0 problem as ``original_qa_nurbs.py``
(five Piola-mapped currents per knot span, volume-weighted coefficients).
The same shells are also solved with ``CurrentVoxelsGrid`` for comparison.

The NURBS map must be a bijection with det(dx/du) > 0. A shell that a
Cartesian voxel grid accepts can still violate this (for example a torus
whose minor radius exceeds its major radius), in which case ``--scale``
shrinks the shell offsets until the map is valid.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import time

import numpy as np
from geomdl import NURBS, operations
from scipy import linalg, sparse
from scipy.interpolate import BSpline
from simsopt.geo import SurfaceRZFourier

from minimal_loop import (MU0, NurbsMap, _cells, _constraints, _copies, _gauss,
                          _mapped, _response, _sources)
from loop_quadrature import periodic_target_loop
from original_qa_nurbs import make_solver_view, physical_basis_scales

HERE = Path(__file__).resolve().parent
INPUTS = HERE / 'inputs'

# Shell recipes and solver settings of the original voxel examples.
# 'normal': extend_via_projected_normal(poff), (poff + coff).
# 'circle': circular torus with R0 = fac1 R00, minor radii fac2 a, fac3 a,
#           a = rc(1, 0) of the plasma boundary.
CASES = {
    'QH': dict(input='input.20210406-01-002-nfp4_QH_000_000240',
               shell=('circle', 1.2, 6., 8.), I_target=0.5e6,
               kappa=1e-6, nu=1e2, thresholds=(5e3, 100 * 5e3, 8)),
    'QI': dict(input='input.QI_nfp2', shell=('normal', .55, .4),
               I_target=0.5e6, kappa=1e-7, nu=1e2,
               thresholds=(2e4, 50 * 2e4, 20)),
    # current_voxels_axisymmetric.py (the tokamak_nosparsity script uses the
    # same shell with kappa=1e-5 and no L0 stage).
    'tokamak': dict(input='input.circular_tokamak', shell=('circle', 1.2, 2., 3.),
                    I_target=30e6, kappa=1e-20, nu=1e5,
                    thresholds=(5e4, 5 * 5e4, 5)),
}


def plasma_surface(case, n, nfp=None):
    """Half-period plasma boundary; the axisymmetric tokamak is run as nfp=2,
    stellsym, exactly as the original voxel scripts did."""
    s = SurfaceRZFourier.from_vmec_input(INPUTS / CASES[case]['input'],
                                         range='half period', nphi=n, ntheta=n)
    if case != 'tokamak':
        return s
    t = SurfaceRZFourier.from_nphi_ntheta(nphi=n, ntheta=n, range='half period',
                                          nfp=2, stellsym=True, mpol=1, ntor=0)
    t.set_rc(0, 0, s.get_rc(0, 0))
    t.set_rc(1, 0, s.get_rc(1, 0))
    t.set_zs(1, 0, s.get_zs(1, 0))
    return t


def shell_surfaces(case, s, scale=1.):
    """Inner and outer shell surfaces; ``scale`` multiplies the offsets."""
    kind, *p = CASES[case]['shell']
    n = len(s.quadpoints_theta)
    if kind == 'normal':
        poff, coff = p[0] * scale, p[1] * scale
        surfaces = []
        for offset in (poff, poff + coff):
            x = SurfaceRZFourier.from_vmec_input(INPUTS / CASES[case]['input'],
                                                 range='half period', nphi=n, ntheta=n)
            x.extend_via_projected_normal(offset)
            surfaces.append(x)
        return surfaces, {'poff_m': poff, 'coff_m': coff}
    fac1, fac2, fac3 = p
    a = s.get_rc(1, 0)
    # Offsets measured from the plasma minor radius a are what get scaled.
    r_in, r_out = a + (fac2 * a - a) * scale, a + (fac3 * a - a) * scale
    surfaces = []
    for r in (r_in, r_out):
        x = SurfaceRZFourier.from_nphi_ntheta(nphi=n, ntheta=n, range='half period',
                                              nfp=s.nfp, stellsym=s.stellsym)
        x.set_rc(0, 0, s.get_rc(0, 0) * fac1)
        x.set_rc(1, 0, r)
        x.set_zs(1, 0, r)
        surfaces.append(x)
    return surfaces, {'R0_m': s.get_rc(0, 0) * fac1, 'r_inner_m': r_in, 'r_outer_m': r_out}


# --- NURBS shell (same construction as kernels/m2_current_shell.py) ---------

DEGREE_U, DEGREE_V, N_CONTROL_U, N_CONTROL_V = 3, 3, 20, 16
N_FIT_U, N_FIT_V, FAIRNESS = 80, 41, 1e-8
THICKNESS_KNOTS = (.25, .5, .75)


def _open_uniform(n_control, degree):
    interior = np.arange(1, n_control - degree) / (n_control - degree)
    return np.concatenate((np.zeros(degree + 1), interior, np.ones(degree + 1))).tolist()


def _basis(t, knots, degree, derivative=0):
    n = len(knots) - degree - 1
    return np.asarray(BSpline(knots, np.eye(n), degree, extrapolate=False)(t, nu=derivative))


def _grid(surface, u, v):
    """Points at poloidal u and half-period toroidal v, both in [0, 1]."""
    uu, vv = np.meshgrid(u, v, indexing='ij')
    points = np.empty((uu.size, 3))
    surface.gamma_lin(points, vv.ravel() / (2. * surface.nfp), uu.ravel())
    return points.reshape(len(u), len(v), 3)


def _constraints_control(knots_u, nfp, stellsym):
    """C2 poloidal closure, and control points on and mirror-symmetric about
    the two half-period stellarator planes."""
    def index(i, j, c):
        return 3 * (i * N_CONTROL_V + j) + c
    rows = []
    for derivative in range(DEGREE_U):
        ends = _basis(np.array([0., 1.]), knots_u, DEGREE_U, derivative)
        for j in range(N_CONTROL_V):
            for c in range(3):
                row = np.zeros(3 * N_CONTROL_U * N_CONTROL_V)
                for i, coefficient in enumerate(ends[0] - ends[1]):
                    row[index(i, j, c)] = coefficient
                rows.append(row)
    if stellsym:
        for j, phi in ((0, 0.), (N_CONTROL_V - 1, np.pi / nfp)):
            for i in range(N_CONTROL_U):
                row = np.zeros(3 * N_CONTROL_U * N_CONTROL_V)
                row[index(i, j, 0)], row[index(i, j, 1)] = -np.sin(phi), np.cos(phi)
                rows.append(row)
            for i in range((N_CONTROL_U + 1) // 2):
                for c, sign in ((0, -1.), (1, -1.), (2, 1.)):
                    row = np.zeros(3 * N_CONTROL_U * N_CONTROL_V)
                    row[index(i, j, c)] = 1.
                    row[index(N_CONTROL_U - 1 - i, j, c)] = sign
                    rows.append(row)
    rows = np.asarray(rows)
    _, r, pivots = linalg.qr(rows.T, mode='economic', pivoting=True)
    d = np.abs(np.diag(r))
    rank = np.count_nonzero(d > max(rows.shape) * np.finfo(float).eps * d.max())
    return rows[pivots[:rank]]


def build_nurbs_shell(inner, outer):
    """Fit both surfaces with one basis and loft them into a 4-layer volume."""
    u = np.linspace(0., 1., N_FIT_U, endpoint=False)
    v = np.linspace(0., 1., N_FIT_V)
    ku, kv = _open_uniform(N_CONTROL_U, DEGREE_U), _open_uniform(N_CONTROL_V, DEGREE_V)
    fit = np.kron(_basis(u, ku, DEGREE_U), _basis(v, kv, DEGREE_V))
    d2 = lambda n: np.array([np.r_[np.zeros(i), 1., -2., 1., np.zeros(n - 3 - i)]
                             for i in range(n - 2)])
    fair = np.vstack((np.kron(d2(N_CONTROL_U), np.eye(N_CONTROL_V)),
                      np.kron(np.eye(N_CONTROL_U), d2(N_CONTROL_V))))
    gram, fair = fit.T @ fit, fair.T @ fair
    hessian = gram + FAIRNESS * np.trace(gram) / np.trace(fair) * fair
    hessian = np.kron(hessian + 1e-13 * np.eye(len(hessian)), np.eye(3))
    C = _constraints_control(ku, inner.nfp, inner.stellsym)
    kkt = np.block([[hessian, C.T], [C, np.zeros((len(C), len(C)))]])
    controls = []
    for surface in (inner, outer):
        rhs = np.concatenate(((fit.T @ _grid(surface, u, v).reshape(-1, 3)).ravel(),
                              np.zeros(len(C))))
        controls.append(linalg.solve(kkt, rhs, assume_a='sym')[:len(hessian)]
                        .reshape(N_CONTROL_U, N_CONTROL_V, 3))
    volume = NURBS.Volume(normalize_kv=False)
    volume.degree_u, volume.degree_v, volume.degree_w = DEGREE_U, DEGREE_V, 1
    # geomdl flat index: v + nv * (u + nu * w).
    volume.set_ctrlpts([[*controls[k][i, j], 1.] for k in range(2)
                        for i in range(N_CONTROL_U) for j in range(N_CONTROL_V)],
                       N_CONTROL_U, N_CONTROL_V, 2)
    volume.knotvector_u, volume.knotvector_v = ku, kv
    volume.knotvector_w = [0., 0., 1., 1.]
    for knot in THICKNESS_KNOTS:
        operations.insert_knot(volume, [None, None, knot], [0, 0, 1])
    return volume, controls


def jacobian_audit(volume, n=(60, 40, 9)):
    """Sample det(d x / d(u, v, w)) of the volume on a dense parameter grid."""
    g = [np.linspace(1e-6, 1 - 1e-6, k) for k in n]
    p = np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3)
    mapping = NurbsMap.__new__(NurbsMap)
    knots = tuple(np.asarray(getattr(volume, f'knotvector_{a}'), float) for a in 'uvw')
    degrees = tuple(int(getattr(volume, f'degree_{a}')) for a in 'uvw')
    shape = tuple(int(getattr(volume, f'ctrlpts_size_{a}')) for a in 'uvw')
    mapping.controls = np.asarray(volume.ctrlptsw, float).reshape(
        shape[2], shape[0], shape[1], 4).transpose(1, 2, 0, 3)
    mapping.splines = tuple(BSpline(k, np.eye(m), d, extrapolate=False)
                            for k, m, d in zip(knots, shape, degrees))
    x, _, det = mapping._evaluate_raw(p)
    sign = np.sign(np.median(det))
    det = det * sign
    R = np.hypot(x[:, 0], x[:, 1])
    return {'det_min': float(det.min()), 'det_max': float(det.max()),
            'nonpositive_fraction': float(np.mean(det <= 0)),
            'R_min_m': float(R.min()), 'valid': bool(det.min() > 0)}


def spans_of(geometry):
    spans = []
    for axis, knots in enumerate(geometry.knots):
        unique = np.unique(knots)
        intervals = np.column_stack((unique[:-1], unique[1:]))[
            np.diff(unique) > 32 * np.finfo(float).eps]
        if axis == 0 and geometry.flip_u:
            intervals = np.column_stack((1. - intervals[::-1, 1], 1. - intervals[::-1, 0]))
        spans.append(intervals)
    return tuple(len(a) for a in spans), tuple(spans)


# --- Metrics shared by both discretizations ---------------------------------

def surface_metrics(s, B):
    """f_B = (1/2) int (B.n)^2 dA over the full torus [T^2 m^2] and
    <|B.n|>/<|B|> (area-weighted), from B of shape (points, 3) on the
    half-period grid of ``s`` (normal() is per unit full-torus parameter)."""
    N = s.normal().reshape(-1, 3)
    dA = np.linalg.norm(N, axis=1)
    Bn = np.sum(B * N, axis=1) / dA
    return {'f_B': float(0.5 * np.mean(Bn ** 2 * dA)),
            'Bn_over_B': float(np.sum(np.abs(Bn) * dA) / np.sum(np.linalg.norm(B, axis=1) * dA))}


# --- NURBS solve -------------------------------------------------------------

def solve_nurbs(case, scale, out, nu=None, thresholds=None, n_obs=32, n_val=36, max_iter=20, rs_max_iter=20):
    from simsopt.solve import relax_and_split_minres
    cfg = CASES[case]
    nu = cfg['nu'] if nu is None else nu
    s = plasma_surface(case, n_obs)
    (inner, outer), shell = shell_surfaces(case, s, scale)
    volume, _ = build_nurbs_shell(inner, outer)
    audit = jacobian_audit(volume)
    report = {'case': case, 'method': 'NURBS-IGA', 'scale': scale, **shell, 'jacobian': audit}
    if not audit['valid']:
        report['error'] = 'NURBS shell map is folded (det <= 0)'
        return report, None
    geometry = NurbsMap(volume)
    shape, spans = spans_of(geometry)
    _, bounds = _cells(shape, spans)
    scales = np.stack([physical_basis_scales(geometry, b) for b in bounds])
    V = (8. * scales[:, 3]) ** 1.5
    scales = scales / np.sqrt(V / V.mean())[:, None]
    sources, wb, items = _sources(geometry, shape, order=3, spans=spans)
    wb = wb * (scales[:, None, :, None] / 1e6)
    Phi = (np.stack([it['basis'] for it in items]) * scales[:, None, :, None]).transpose(2, 0, 1, 3)
    pts, nrm = s.gamma().reshape(-1, 3), s.unitnormal().reshape(-1, 3)
    B = _response(pts, nrm, sources, wb, s.nfp, s.stellsym)
    B *= np.sqrt(np.linalg.norm(s.normal(), axis=2).ravel() / len(pts))[:, None]
    loop = periodic_target_loop(s, 128)
    I = _response(loop.gamma().reshape(-1, 3), loop.gammadash().reshape(-1, 3),
                  sources, wb, s.nfp, s.stellsym).mean(0)
    C = sparse.csc_matrix(_constraints(shape)) @ sparse.diags(scales.ravel())
    view = make_solver_view(B, I, C, Phi, target_current_A=cfg['I_target'], nfp=s.nfp)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        dense = relax_and_split_minres(view, OUT_DIR=str(out) + '/', kappa=cfg['kappa'],
                                       sigma=1., nu=1e100, l0_thresholds=[0.],
                                       max_iter=5000, rs_max_iter=1, precondition=True)
        base = dense['alpha_opt'].copy()
        t = np.linspace(*(thresholds or cfg['thresholds'])[:2], (thresholds or cfg['thresholds'])[2])
        relax_and_split_minres(view, OUT_DIR=str(out) + '/', kappa=cfg['kappa'], sigma=1.,
                               alpha0=base, nu=nu, l0_thresholds=t, max_iter=max_iter,
                               rs_max_iter=rs_max_iter, precondition=True)
    solve_time = time.time() - t0
    val = plasma_surface(case, n_val)
    vp = val.gamma().reshape(-1, 3)
    R = np.stack([_response(vp, np.tile(e, (len(vp), 1)), sources, wb, val.nfp, val.stellsym)
                  for e in np.eye(3)], axis=1)          # (points, 3, dofs)
    active = np.linalg.norm(view.w.reshape(-1, 5), axis=1) > 0
    report.update({'n_cells': int(len(bounds)), 'shape': list(shape), 'nu': nu,
                   'thresholds': [float(t[0]), float(t[-1]), len(t)],
                   'shell_volume_m3': float(V.sum()), 'solve_time_s': solve_time,
                   'active_cells': int(active.sum()),
                   'active_volume_fraction': float(V[active].sum() / V.sum())})
    for name, x in (('dense', base), ('sparse_alpha', view.alphas), ('sparse_w', view.w)):
        report[name] = {'I_A': float(I @ x / MU0), 'constraint_max_A': float(abs(C @ x).max()),
                        **surface_metrics(val, R @ x)}
    np.savez_compressed(out / 'solution.npz', alpha_dense=base, alpha=view.alphas, w=view.w,
                        volumes=V, points=sources, J=view.J, J_w=view.J_sparse)
    return report, view


# --- Voxel solve -------------------------------------------------------------

def solve_voxels(case, scale, out, nu=None, thresholds=None, Nx=20, n_obs=32, n_val=36, max_iter=20, rs_max_iter=20):
    from simsopt.geo import CurrentVoxelsGrid
    from simsopt.field import CurrentVoxelsField
    from simsopt.solve import relax_and_split_minres
    cfg = CASES[case]
    nu = cfg['nu'] if nu is None else nu
    s = plasma_surface(case, n_obs)
    (inner, outer), shell = shell_surfaces(case, s, scale)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        grid = CurrentVoxelsGrid(s, inner, outer, Nx=Nx, Ny=Nx, Nz=Nx, Itarget=cfg['I_target'])
        dense = relax_and_split_minres(grid, out_dir=str(out) + '/', kappa=cfg['kappa'],
                                       max_iter=5000, precondition=True)
        base = dense['alpha_opt'].copy()
        J_dense = grid.J.copy()
        t = np.linspace(*(thresholds or cfg['thresholds'])[:2], (thresholds or cfg['thresholds'])[2])
        relax_and_split_minres(grid, out_dir=str(out) + '/', kappa=cfg['kappa'], alpha0=base,
                               nu=nu, l0_thresholds=t, max_iter=max_iter,
                               rs_max_iter=rs_max_iter, precondition=True)
    solve_time = time.time() - t0
    val = plasma_surface(case, n_val)
    full = grid.coil_range == 'full torus'
    active = np.linalg.norm(grid.w.reshape(-1, 5), axis=1) > 0
    report = {'case': case, 'method': 'voxels', 'scale': scale, **shell, 'Nx': Nx,
              'nu': nu, 'thresholds': [float(t[0]), float(t[-1]), len(t)],
              'n_cells': int(grid.N_grid), 'solve_time_s': solve_time,
              'cell_volume_m3': float(grid.dx * grid.dy * grid.dz),
              'shell_volume_m3': float(grid.N_grid * grid.dx * grid.dy * grid.dz),
              'active_cells': int(active.sum()),
              'active_volume_fraction': float(active.mean())}
    for name, x, J in (('dense', base, J_dense), ('sparse_alpha', grid.alphas, grid.J),
                       ('sparse_w', grid.w, grid.J_sparse)):
        field = CurrentVoxelsField(J, grid.XYZ_integration, grid.grid_scaling,
                                   nfp=1 if full else s.nfp, stellsym=not full and s.stellsym)
        field.set_points(val.gamma().reshape(-1, 3))
        report[name] = {'I_A': float(grid.Itarget_matrix @ x / MU0),
                        'constraint_max_A': float(abs(grid.C @ x).max()),
                        **surface_metrics(val, field.B())}
    np.savez_compressed(out / 'solution.npz', alpha_dense=base, alpha=grid.alphas, w=grid.w,
                        points=grid.XYZ_integration, J=grid.J, J_w=grid.J_sparse)
    return report, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=sorted(CASES))
    parser.add_argument('--method', choices=('nurbs', 'voxels'), default='nurbs')
    parser.add_argument('--scale', type=float, default=1.)
    parser.add_argument('--nu', type=float, default=None, help='sparse-stage nu (default: the voxel example value)')
    parser.add_argument('--thresholds', type=float, nargs=3, default=None,
                        metavar=('MIN', 'MAX', 'N'), help='L0 schedule linspace(MIN, MAX, N)')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--output', type=Path, default=HERE / 'multi_case_output')
    args = parser.parse_args()
    tag = f'{args.case}_{args.method}_scale{args.scale:g}' + (f'_nu{args.nu:g}' if args.nu else '') + (
        '_t{:g}-{:g}x{:g}'.format(*args.thresholds) if args.thresholds else '')
    out = args.output / tag
    if args.audit_only:
        s = plasma_surface(args.case, 32)
        (inner, outer), shell = shell_surfaces(args.case, s, args.scale)
        report = {'case': args.case, 'scale': args.scale, **shell,
                  'jacobian': jacobian_audit(build_nurbs_shell(inner, outer)[0])}
    elif args.method == 'nurbs':
        th = None if args.thresholds is None else (*args.thresholds[:2], int(args.thresholds[2]))
        report, _ = solve_nurbs(args.case, args.scale, out, nu=args.nu, thresholds=th)
    else:
        th = None if args.thresholds is None else (*args.thresholds[:2], int(args.thresholds[2]))
        report, _ = solve_voxels(args.case, args.scale, out, nu=args.nu, thresholds=th)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
