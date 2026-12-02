#!/usr/bin/env python
"""M2: construct the compatible finite-thickness NURBS current shell."""

import numpy as np
from geomdl import NURBS
from scipy import linalg
from scipy.interpolate import BSpline
from simsopt.geo import SurfaceRZFourier

from .m0_parameters import nphi, ntheta, s, surface_filename
from ..runtime import current_case


poff = current_case().shell_offset
coff = current_case().shell_thickness

degree_u = 3
degree_v = 3
degree_w = 1
n_control_u = 20
n_control_v = 16
n_fit_u = 80
n_fit_v = 41
fairness = 1.0e-8
knotvector_w = [0.0, 0.0, 1.0, 1.0]

current_shell_degrees = (degree_u, degree_v, degree_w)
current_shell_control_shape = (n_control_u, n_control_v, 2)
current_shell_parameter_ranges = ((0.0, 1.0),) * 3
current_shell_periodic_directions = (True, False, False)


def _open_uniform_knotvector(n_control, degree):
    interior_count = n_control - degree - 1
    interior = np.arange(1, interior_count + 1) / (interior_count + 1)
    return np.concatenate(
        (np.zeros(degree + 1), interior, np.ones(degree + 1))
    ).tolist()


def _basis_matrix(parameters, knotvector, degree, derivative=0):
    n_control = len(knotvector) - degree - 1
    spline = BSpline(knotvector, np.eye(n_control), degree, extrapolate=False)
    return np.asarray(spline(parameters, nu=derivative))


def _evaluate_fourier_grid(surface, u, v):
    uu, vv = np.meshgrid(u, v, indexing="ij")
    points = np.empty((uu.size, 3))
    surface.gamma_lin(points, vv.ravel() / (2.0 * surface.nfp), uu.ravel())
    return points.reshape(len(u), len(v), 3)


def _second_difference_matrix(size):
    matrix = np.zeros((size - 2, size))
    for row in range(size - 2):
        matrix[row, row : row + 3] = (1.0, -2.0, 1.0)
    return matrix


def _constraint_matrix(knotvector_u):
    """Enforce C2 poloidal closure and half-period stellarator symmetry."""

    n_scalar = n_control_u * n_control_v
    rows = []

    def index(i, j, component):
        return 3 * (i * n_control_v + j) + component

    # Match the value and first two derivatives at the poloidal seam.
    for derivative in range(degree_u):
        endpoint_basis = _basis_matrix(
            np.array([0.0, 1.0]), knotvector_u, degree_u, derivative
        )
        difference = endpoint_basis[0] - endpoint_basis[1]
        for j in range(n_control_v):
            for component in range(3):
                row = np.zeros(3 * n_scalar)
                for i, coefficient in enumerate(difference):
                    row[index(i, j, component)] = coefficient
                rows.append(row)

    # The v ends are the two original half-period symmetry planes.
    if s.stellsym:
        for j, alpha in ((0, 0.0), (n_control_v - 1, np.pi / s.nfp)):
            for i in range(n_control_u):
                plane = np.zeros(3 * n_scalar)
                plane[index(i, j, 0)] = -np.sin(alpha)
                plane[index(i, j, 1)] = np.cos(alpha)
                rows.append(plane)
            for i in range((n_control_u + 1) // 2):
                mirror = n_control_u - 1 - i
                for component, sign in ((0, -1.0), (1, -1.0), (2, 1.0)):
                    row = np.zeros(3 * n_scalar)
                    row[index(i, j, component)] = 1.0
                    row[index(mirror, j, component)] = sign
                    rows.append(row)

    constraints = np.asarray(rows)
    _, triangular, pivots = linalg.qr(
        constraints.T, mode="economic", pivoting=True
    )
    diagonal = np.abs(np.diag(triangular))
    tolerance = max(constraints.shape) * np.finfo(float).eps * diagonal.max()
    rank = np.count_nonzero(diagonal > tolerance)
    return constraints[np.asarray(pivots[:rank], dtype=int)]


def _fit_compatible_control_nets(inner_targets, outer_targets, u, v, knots_u, knots_v):
    """Fit both surfaces with the same basis, matrix, and control ordering."""

    basis_u = _basis_matrix(u, knots_u, degree_u)
    basis_v = _basis_matrix(v, knots_v, degree_v)
    fit_matrix = np.kron(basis_u, basis_v)

    difference_u = _second_difference_matrix(n_control_u)
    difference_v = _second_difference_matrix(n_control_v)
    fairness_matrix = np.vstack(
        (
            np.kron(difference_u, np.eye(n_control_v)),
            np.kron(np.eye(n_control_u), difference_v),
        )
    )
    gram = fit_matrix.T @ fit_matrix
    fair_gram = fairness_matrix.T @ fairness_matrix
    scale = np.trace(gram) / np.trace(fair_gram)
    scalar_hessian = gram + fairness * scale * fair_gram
    scalar_hessian += np.eye(scalar_hessian.shape[0]) * 1.0e-13
    hessian = np.kron(scalar_hessian, np.eye(3))

    constraints = _constraint_matrix(knots_u)
    n_unknown = hessian.shape[0]
    kkt_matrix = np.block(
        [
            [hessian, constraints.T],
            [constraints, np.zeros((len(constraints), len(constraints)))],
        ]
    )

    def solve(targets):
        right = fit_matrix.T @ targets.reshape(-1, 3)
        right = np.concatenate((right.ravel(), np.zeros(len(constraints))))
        solution = linalg.solve(kkt_matrix, right, assume_a="sym")[:n_unknown]
        return solution.reshape(n_control_u, n_control_v, 3)

    return solve(inner_targets), solve(outer_targets)


def _make_nurbs_surface(control_points, knots_u, knots_v):
    surface = NURBS.Surface(normalize_kv=False)
    surface.degree_u = degree_u
    surface.degree_v = degree_v
    weighted_points = [
        [*control_points[i, j], 1.0]
        for i in range(n_control_u)
        for j in range(n_control_v)
    ]
    surface.set_ctrlpts(weighted_points, n_control_u, n_control_v)
    surface.knotvector_u = knots_u
    surface.knotvector_v = knots_v
    return surface


def _make_nurbs_volume(inner_control, outer_control, knots_u, knots_v):
    control_points = np.stack((inner_control, outer_control), axis=2)
    volume = NURBS.Volume(normalize_kv=False)
    volume.degree_u = degree_u
    volume.degree_v = degree_v
    volume.degree_w = degree_w

    # geomdl flat index: v + nv * (u + nu * w).
    weighted_points = [
        [*control_points[i, j, k], 1.0]
        for k in range(2)
        for i in range(n_control_u)
        for j in range(n_control_v)
    ]
    volume.set_ctrlpts(weighted_points, n_control_u, n_control_v, 2)
    volume.knotvector_u = knots_u
    volume.knotvector_v = knots_v
    volume.knotvector_w = knotvector_w
    return volume


def build_current_shell():
    """Build two compatible surfaces and their single NURBS volume."""

    if n_control_u <= degree_u or n_control_v <= degree_v or s.nfp < 1:
        raise ValueError("Invalid M2 spline dimensions or nfp")

    # Reuse the original projected R-Z normal offset and Fourier refit.
    inner_fourier = SurfaceRZFourier.from_vmec_input(
        surface_filename, range="half period", nphi=nphi, ntheta=ntheta
    )
    outer_fourier = SurfaceRZFourier.from_vmec_input(
        surface_filename, range="half period", nphi=nphi, ntheta=ntheta
    )
    inner_fourier.extend_via_projected_normal(poff)
    outer_fourier.extend_via_projected_normal(poff + coff)

    # Fit both Fourier surfaces on one original (u, v) parameter grid.
    u = np.linspace(0.0, 1.0, n_fit_u, endpoint=False)
    v = np.linspace(0.0, 1.0, n_fit_v, endpoint=True)
    inner_targets = _evaluate_fourier_grid(inner_fourier, u, v)
    outer_targets = _evaluate_fourier_grid(outer_fourier, u, v)
    knots_u = _open_uniform_knotvector(n_control_u, degree_u)
    knots_v = _open_uniform_knotvector(n_control_v, degree_v)
    inner_control, outer_control = _fit_compatible_control_nets(
        inner_targets, outer_targets, u, v, knots_u, knots_v
    )

    if not np.isfinite(inner_control).all() or not np.isfinite(outer_control).all():
        raise ValueError("M2 fitting produced non-finite control points")

    inner_bspline = _make_nurbs_surface(inner_control, knots_u, knots_v)
    outer_bspline = _make_nurbs_surface(outer_control, knots_u, knots_v)
    volume = _make_nurbs_volume(inner_control, outer_control, knots_u, knots_v)
    if len(volume.ctrlpts) != n_control_u * n_control_v * 2:
        raise RuntimeError("M2 NURBS volume control-grid construction failed")

    return inner_fourier, outer_fourier, inner_bspline, outer_bspline, volume


(
    inner_fourier_surface,
    outer_fourier_surface,
    inner_bspline_surface,
    outer_bspline_surface,
    current_shell_volume,
) = build_current_shell()

current_shell_knotvectors = (
    list(current_shell_volume.knotvector_u),
    list(current_shell_volume.knotvector_v),
    list(current_shell_volume.knotvector_w),
)

__all__ = [
    "poff",
    "coff",
    "build_current_shell",
    "inner_fourier_surface",
    "outer_fourier_surface",
    "inner_bspline_surface",
    "outer_bspline_surface",
    "current_shell_volume",
    "current_shell_degrees",
    "current_shell_knotvectors",
    "current_shell_control_shape",
    "current_shell_parameter_ranges",
    "current_shell_periodic_directions",
]
