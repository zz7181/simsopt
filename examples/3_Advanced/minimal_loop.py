"""Five divergence-free cell currents on a fitted QA NURBS volume.

This is a small validation experiment, not a replacement for CurrentVoxelsGrid.
The local current coefficients are in MA; geometry and observations are in SI.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy import linalg
from scipy.interpolate import BSpline
import simsoptpp as sopp
from loop_quadrature import (DEFAULT_LOOP_POINTS, loop_quadrature_metadata,
                             periodic_target_loop)


HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent
NURBS_RESEARCH = EXAMPLES / 'de_rham_NURBS+relax_split_method'
QA_INPUT = (EXAMPLES / '../../tests/test_files/input.LandremanPaul2021_QA').resolve()
MU0 = 4 * np.pi * 1e-7
REFERENCE_FACE_FLUX = np.array([
    [-4, 0, 0, 4, 4], [4, 0, 0, 4, 4],
    [0, -4, 0, -4, 0], [0, 4, 0, -4, 0],
    [0, 0, -4, 0, -4], [0, 0, 4, 0, -4],
], dtype=float)


def basis(parent: np.ndarray) -> np.ndarray:
    """Return five reference current vectors with shape (points, 5, 3)."""
    point = np.asarray(parent, dtype=float)
    if point.ndim != 2 or point.shape[1] != 3:
        raise ValueError('parent must have shape (points, 3)')
    result = np.zeros((len(point), 5, 3))
    result[:, 0, 0] = result[:, 1, 1] = result[:, 2, 2] = 1.
    result[:, 3, 0], result[:, 3, 1] = point[:, 0], -point[:, 1]
    result[:, 4, 0], result[:, 4, 2] = point[:, 0], -point[:, 2]
    return result


def piola(reference: np.ndarray, jacobian: np.ndarray) -> np.ndarray:
    """Contravariant map of current density; Jacobian includes cell widths."""
    determinant = np.linalg.det(jacobian)
    if not np.isfinite(determinant).all() or np.any(determinant <= 0):
        raise ValueError('Physical element map must preserve orientation')
    return np.einsum('qij,qaj->qai', jacobian, reference) / determinant[:, None, None]


class NurbsMap:
    """Evaluate a geomdl trivariate NURBS and its exact first derivatives."""

    def __init__(self, volume):
        self.knots = tuple(np.asarray(getattr(volume, f'knotvector_{axis}'), float)
                           for axis in 'uvw')
        self.degrees = tuple(int(getattr(volume, f'degree_{axis}')) for axis in 'uvw')
        self.shape = tuple(int(getattr(volume, f'ctrlpts_size_{axis}')) for axis in 'uvw')
        self.controls = np.asarray(volume.ctrlptsw, float).reshape(
            self.shape[2], self.shape[0], self.shape[1], 4).transpose(1, 2, 0, 3)
        self.splines = tuple(BSpline(k, np.eye(n), p, extrapolate=False)
                             for k, n, p in zip(self.knots, self.shape, self.degrees))
        _, _, determinant = self._evaluate_raw(np.array([[.37, .43, .51]]))
        self.flip_u = bool(determinant[0] < 0)
    
    def _evaluate_raw(self, points):
        values = [s(points[:, axis]) for axis, s in enumerate(self.splines)]
        derivatives = [s(points[:, axis], nu=1) for axis, s in enumerate(self.splines)]
        homogeneous = np.einsum('ni,nj,nk,ijkc->nc', *values, self.controls,
                                optimize=True)
        position = homogeneous[:, :3] / homogeneous[:, 3, None]
        tangents = []
        for axis in range(3):
            active = values.copy()
            active[axis] = derivatives[axis]
            derivative = np.einsum('ni,nj,nk,ijkc->nc', *active, self.controls,
                                   optimize=True)
            tangents.append((derivative[:, :3] - position * derivative[:, 3, None])
                            / homogeneous[:, 3, None])
        jacobian = np.stack(tangents, axis=2)
        return position, jacobian, np.linalg.det(jacobian)
    
    def evaluate(self, parameters: np.ndarray):
        points = np.asarray(parameters, dtype=float).copy()
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError('parameters must have shape (points, 3)')
        if self.flip_u:
            points[:, 0] = 1. - points[:, 0]
        position, jacobian, determinant = self._evaluate_raw(points)
        if self.flip_u:
            jacobian[:, :, 0] *= -1.
            determinant *= -1.
        if not np.isfinite(determinant).all() or np.any(determinant <= 0):
            raise ValueError('NURBS volume has a folded or singular cell')
        return position, jacobian, determinant


def _gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    q = np.stack(np.meshgrid(x, x, x, indexing='ij'), axis=-1).reshape(-1, 3)
    weights = np.prod(np.stack(np.meshgrid(w, w, w, indexing='ij'), axis=-1), axis=-1)
    return q, weights.ravel()


def _mapped(geometry, bounds, parent):
    cell = np.asarray(bounds, float)
    half = (cell[:, 1] - cell[:, 0]) / 2.
    if np.any(half <= 0):
        raise ValueError('Every parameter cell must have positive width')
    parameters = cell.mean(axis=1) + parent * half
    physical, jacobian_param, _ = geometry.evaluate(parameters)
    jacobian = jacobian_param * half[None, None, :]
    return physical, jacobian


def cell_quadrature(geometry, bounds, order=3, check_divergence=True):
    parent, parent_weights = _gauss(order)
    physical, jacobian = _mapped(geometry, bounds, parent)
    determinant = np.linalg.det(jacobian)
    currents = piola(basis(parent), jacobian)
    maximum_divergence = None
    if check_divergence:
        # Independent Cartesian divergence: dJ/dx = (dJ/dxi) (dx/dxi)^-1.
        eps = 1e-5
        derivatives = []
        for axis in range(3):
            shift = np.zeros(3)
            shift[axis] = eps
            _, jac_plus = _mapped(geometry, bounds, parent + shift)
            _, jac_minus = _mapped(geometry, bounds, parent - shift)
            j_plus = piola(basis(parent + shift), jac_plus)
            j_minus = piola(basis(parent - shift), jac_minus)
            derivatives.append((j_plus - j_minus) / (2 * eps))
        djdparent = np.stack(derivatives, axis=-1)  # (q,b,xyz,param)
        inverse = np.linalg.inv(jacobian)
        divergence = np.einsum('qaik,qki->qa', djdparent, inverse)
        maximum_divergence = float(np.max(np.abs(divergence)))
    return {'points': physical, 'jacobian': jacobian, 'det': determinant,
            'weights': determinant * parent_weights, 'basis': currents,
            'max_divergence': maximum_divergence}


def face_flux(geometry, bounds, face, coefficients, order=4):
    """Integrate J dot outward physical normal on a curved cell face."""
    if face not in range(6):
        raise ValueError('face must be one of 0,...,5')
    x, w = np.polynomial.legendre.leggauss(order)
    other = [axis for axis in range(3) if axis != face // 2]
    parent = np.empty((order * order, 3))
    parent[:, face // 2] = -1. if face % 2 == 0 else 1.
    parent[:, other] = np.stack(np.meshgrid(x, x, indexing='ij'), axis=-1).reshape(-1, 2)
    _, jacobian = _mapped(geometry, bounds, parent)
    j = np.einsum('qai,a->qi', piola(basis(parent), jacobian), coefficients)
    cyclic = ((1, 2), (2, 0), (0, 1))[face // 2]
    area = np.cross(jacobian[:, :, cyclic[0]], jacobian[:, :, cyclic[1]])
    if face % 2 == 0:
        area *= -1.
    face_weights = np.outer(w, w).ravel()
    return float(np.einsum('qi,qi,q->', j, area, face_weights))


@lru_cache(maxsize=1)
def load_qa_geometry():
    """Load the existing, orientation-checked QA NURBS shell."""
    sys.path.insert(0, str(NURBS_RESEARCH))
    from de_rham_nurbs_physical import CaseConfig
    from de_rham_nurbs_physical.runtime import configure_case
    configure_case(CaseConfig(plasma_file=QA_INPUT, kappa=1.))
    from de_rham_nurbs_physical.kernels import m2_current_shell as shell
    return (NurbsMap(shell.current_shell_volume), shell.s,
            shell.inner_fourier_surface, shell.outer_fourier_surface)


def audit_original_shell(n_u=30, n_v=25):
    """Sample the original 0.5/0.3 Fourier-offset linear loft orientation."""
    load_qa_geometry()
    from simsopt.geo import SurfaceRZFourier
    from de_rham_nurbs_physical.kernels import m2_current_shell as shell
    surfaces = [SurfaceRZFourier.from_vmec_input(
        QA_INPUT, range='half period', nphi=32, ntheta=32) for _ in range(2)]
    surfaces[0].extend_via_projected_normal(.5)
    surfaces[1].extend_via_projected_normal(.8)
    u = np.linspace(.01, .99, n_u)
    v = np.linspace(.01, .99, n_v)
    inner, outer = [shell._evaluate_fourier_grid(s, u, v) for s in surfaces]
    extrema = []
    inverted = 0
    for w in (0., .5, 1.):
        points = (1 - w) * inner + w * outer
        du = np.gradient(points, u, axis=0)
        dv = np.gradient(points, v, axis=1)
        determinant = np.einsum('...i,...i->...', np.cross(du, dv), outer - inner)
        extrema.extend((float(determinant.min()), float(determinant.max())))
        inverted += int(np.count_nonzero(determinant > 0))
    return {'offset_m': .5, 'thickness_m': .3,
            'sample_count': int(3 * n_u * n_v),
            'inverted_samples': inverted,
            'signed_jacobian_min': min(extrema),
            'signed_jacobian_max': max(extrema)}


def _cells(shape, spans=None):
    indices = list(np.ndindex(shape))
    if spans is None:
        spans = tuple(np.column_stack((np.arange(n) / n, np.arange(1, n + 1) / n))
                      for n in shape)
    if tuple(len(axis) for axis in spans) != tuple(shape):
        raise ValueError('Parameter spans must match the cell shape')
    bounds = np.array([[spans[axis][i] for axis, i in enumerate(index)]
                       for index in indices], float)
    return indices, bounds


def _constraints(shape):
    """Match interior, periodic and stellarator seams; close both shell walls."""
    indices, _ = _cells(shape)
    lookup = {index: i for i, index in enumerate(indices)}
    rows = []
    for element, index in enumerate(indices):
        for axis in (0, 1, 2):
            neighbor = list(index)
            neighbor[axis] += 1
            if neighbor[axis] == shape[axis]:
                if axis != 0:
                    continue
                neighbor[axis] = 0
            row = np.zeros((len(indices), 5))
            row[element] += REFERENCE_FACE_FLUX[2 * axis + 1]
            row[lookup[tuple(neighbor)]] += REFERENCE_FACE_FLUX[2 * axis]
            rows.append(row.ravel())
        if index[2] == 0:
            row = np.zeros((len(indices), 5))
            row[element] = REFERENCE_FACE_FLUX[4]
            rows.append(row.ravel())
        if index[2] == shape[2] - 1:
            row = np.zeros((len(indices), 5))
            row[element] = REFERENCE_FACE_FLUX[5]
            rows.append(row.ravel())
    # At each v endpoint the stellarator copy has reversed poloidal order
    # and current sign. Matching physical outward flux therefore requires
    # equal source face fluxes for i and n_u-1-i. Each pair is entered once.
    for v, face in ((0, 2), (shape[1] - 1, 3)):
        for u in range(shape[0] // 2):
            mirror_u = shape[0] - 1 - u
            for w in range(shape[2]):
                row = np.zeros((len(indices), 5))
                row[lookup[u, v, w]] += REFERENCE_FACE_FLUX[face]
                row[lookup[mirror_u, v, w]] -= REFERENCE_FACE_FLUX[face]
                rows.append(row.ravel())
    return np.asarray(rows)


def _v_seam_mismatch(alpha, shape):
    coefficients = np.asarray(alpha).reshape(*shape, 5)
    errors = []
    for v, face in ((0, 2), (shape[1] - 1, 3)):
        face_fluxes = np.einsum('uwc,c->uw', coefficients[:, v],
                                REFERENCE_FACE_FLUX[face])
        errors.append(np.max(np.abs(face_fluxes - face_fluxes[::-1])))
    return float(max(errors))


def _copies(nfp, stellsym):
    reflection = np.diag([1., -1., -1.])
    for stellarator in ((False, True) if stellsym else (False,)):
        for field_period in range(nfp):
            theta = 2 * np.pi * field_period / nfp
            rotation = np.array([[np.cos(theta), -np.sin(theta), 0.],
                                 [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]])
            point_map = rotation @ reflection if stellarator else rotation
            current_map = -point_map if stellarator else point_map
            yield point_map, current_map


def _sources(geometry, shape, order=3, spans=None):
    _, bounds = _cells(shape, spans)
    items = [cell_quadrature(geometry, cell, order, check_divergence=False)
             for cell in bounds]
    points = np.stack([item['points'] for item in items])
    currents = np.stack([item['basis'] * item['weights'][:, None, None] * 1e6
                         for item in items])
    return points, currents, items


def _response(targets, test_vectors, sources, weighted_basis, nfp, stellsym):
    response = np.zeros((len(targets), len(sources) * 5))
    for point_map, current_map in _copies(nfp, stellsym):
        for start in range(0, len(sources), 8):
            end = min(start + 8, len(sources))
            xyz = np.ascontiguousarray(np.einsum(
                'ij,eqj->eqi', point_map, sources[start:end]))
            field = np.ascontiguousarray(np.einsum(
                'ij,eqaj->eqai', current_map, weighted_basis[start:end]))
            block = sopp.current_voxels_field_Bext(
                np.ascontiguousarray(targets), xyz, field,
                np.ascontiguousarray(test_vectors))
            response[:, start * 5:end * 5] += np.asarray(block).reshape(len(targets), -1)
    return response


def _surface(n):
    from simsopt.geo import SurfaceRZFourier
    return SurfaceRZFourier.from_vmec_input(
        QA_INPUT, range='half period', nphi=n, ntheta=n)


def solve_toy(shape=(2, 2, 1), n_observation=8, n_validation=None,
              geometry=None, spans=None, loop_points=DEFAULT_LOOP_POINTS):
    """Solve QA on a small five-basis mesh and independently sample Bn."""
    _, base_surface, _, _ = load_qa_geometry()
    if geometry is None:
        geometry = load_qa_geometry()[0]
    n_validation = n_observation if n_validation is None else n_validation
    sources, weighted_basis, cells = _sources(geometry, shape, spans=spans)
    surface = _surface(n_observation)
    observations = surface.gamma().reshape(-1, 3)
    normals = surface.unitnormal().reshape(-1, 3)
    B = _response(observations, normals, sources, weighted_basis,
                  surface.nfp, surface.stellsym)
    loop = periodic_target_loop(base_surface, loop_points)
    loop_response = _response(loop.gamma().reshape(-1, 3),
                              loop.gammadash().reshape(-1, 3),
                              sources, weighted_basis, surface.nfp, surface.stellsym)
    I = loop_response.mean(axis=0)
    area_weight = np.sqrt(np.linalg.norm(surface.normal(), axis=2).ravel()
                          / len(observations))
    A = np.vstack([B * area_weight[:, None], I[None, :]])
    b = np.zeros(len(A))
    b[-1] = MU0 * 5e5
    C = _constraints(shape)
    null = linalg.null_space(C)
    if not len(null.T):
        raise RuntimeError('No divergence-free current channel survived the constraints')
    reduced = A @ null
    ridge = 1e-8
    coefficients = linalg.solve(reduced.T @ reduced + ridge * np.eye(null.shape[1]),
                                reduced.T @ b, assume_a='pos')
    alpha = null @ coefficients
    check_surface = _surface(n_validation)
    check_B = _response(check_surface.gamma().reshape(-1, 3),
                        check_surface.unitnormal().reshape(-1, 3),
                        sources, weighted_basis, surface.nfp, surface.stellsym) @ alpha
    constraint = C @ alpha
    return {
        'shape': list(shape), 'n_elements': len(cells), 'n_dofs': len(alpha),
        'loop_quadrature': loop_quadrature_metadata(loop_points),
        'n_constraints': len(C), 'nullity': null.shape[1],
        'alpha_MA': alpha, 'Bn_RMS_T': float(np.sqrt(np.mean(check_B ** 2))),
        'constraint_max_abs': float(np.max(np.abs(constraint))),
        'constraint_max_A': float(np.max(np.abs(constraint)) * 1e6),
        'v_seam_max_A': _v_seam_mismatch(alpha, shape) * 1e6,
        'I_pred_A': float((I @ alpha) / MU0),
        'target_current_relative_error': float(abs(I @ alpha / MU0 - 5e5) / 5e5),
        'det_min': float(min(np.min(item['det']) for item in cells)),
        'det_max': float(max(np.max(item['det']) for item in cells)),
        'volume_m3': float(sum(np.sum(item['weights']) for item in cells)),
    }


def _legacy_rms():
    """Read the existing QA voxel VTS B_N array without changing its artifact."""
    filename = EXAMPLES / 'current_voxel_examples/current_voxels_QA/biot_savart_current_voxels_30.vts'
    if not filename.is_file():
        return None
    raw = filename.read_bytes()
    header = raw.split(b'<AppendedData encoding="raw">', 1)[0]
    import re
    match = re.search(rb'<DataArray Name="B_N"[^>]*offset="(\d+)"', header)
    if match is None:
        return None
    origin = raw.index(b'<AppendedData encoding="raw">')
    origin = raw.index(b'_', origin) + 1
    start = origin + int(match.group(1))
    length = struct.unpack_from('<Q', raw, start)[0]
    values = np.frombuffer(raw, dtype='<f8', count=length // 8, offset=start + 8)
    return {'Bn_RMS_T': float(np.sqrt(np.mean(values ** 2))),
            'n_plot_points': int(values.size), 'source': str(filename)}


def run_qa():
    geometry, _, inner, outer = load_qa_geometry()
    # Compare the fitted NURBS shell to the same Fourier offsets used above.
    from de_rham_nurbs_physical.kernels import m2_current_shell as shell
    u = np.linspace(0., 1., 24, endpoint=False)
    v = np.linspace(0., 1., 16)
    uu, vv = np.meshgrid(u, v, indexing='ij')
    param = np.column_stack((uu.ravel(), vv.ravel(), np.zeros(uu.size)))
    if geometry.flip_u:
        param[:, 0] = 1. - param[:, 0]
    fitted_inner = geometry.evaluate(param)[0]
    param[:, 2] = 1.
    fitted_outer = geometry.evaluate(param)[0]
    original_inner = shell._evaluate_fourier_grid(inner, u, v).reshape(-1, 3)
    original_outer = shell._evaluate_fourier_grid(outer, u, v).reshape(-1, 3)
    fit_error = max(float(np.max(np.linalg.norm(fitted_inner - original_inner, axis=1))),
                    float(np.max(np.linalg.norm(fitted_outer - original_outer, axis=1))))
    coarse = solve_toy((3, 2, 1), 12, 24)
    fine = solve_toy((6, 4, 2), 12, 24)
    solutions = {'coarse_alpha_MA': coarse.pop('alpha_MA'),
                 'fine_alpha_MA': fine.pop('alpha_MA')}
    report = {'case': 'LandremanPaul2021_QA', 'shell_offset_m': .275,
            'shell_thickness_m': .145, 'field_basis_per_cell': 5,
            'fitted_boundary_max_sample_error_m': fit_error,
            'original_0p5_0p3_shell_audit': audit_original_shell(),
            'coarse': coarse, 'fine': fine,
            'legacy_voxel_plot_reference': _legacy_rms(),
            'comparison_note': ('Coarse and fine use the same fitted QA shell and validation grid. '
                                'The legacy VTS uses a different full-torus plot grid and a '
                                'different regularization/sparsity solve; its RMS is contextual only.')}
    return report, solutions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'results.json')
    args = parser.parse_args()
    report, solutions = run_qa()
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    np.savez_compressed(args.output.with_suffix('.npz'), **solutions)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()