#!/usr/bin/env python
"""M3: IGA element topology, NURBS geometry and volume quadrature data."""

from copy import deepcopy

import numpy as np
from geomdl import operations
from scipy.interpolate import BSpline

from .m2_current_shell import (
    current_shell_degrees,
    current_shell_volume,
)
from ..runtime import current_case


# Fixed face order: (-u, +u, -v, +v, -w, +w).
INTERIOR = 0
PERIODIC_U = 1
STELLARATOR_V_MINUS = 2
STELLARATOR_V_PLUS = 3
CURRENT_SHELL_INNER = 4
CURRENT_SHELL_OUTER = 5
FACE_TAG_NAMES = (
    "INTERIOR",
    "PERIODIC_U",
    "STELLARATOR_V_MINUS",
    "STELLARATOR_V_PLUS",
    "CURRENT_SHELL_INNER",
    "CURRENT_SHELL_OUTER",
)

geometry_orientation = -1
thickness_knots = (0.25, 0.5, 0.75)


def _refine_analysis_volume():
    volume = deepcopy(current_shell_volume)
    original_u = list(volume.knotvector_u)
    original_v = list(volume.knotvector_v)
    for knot in thickness_knots:
        operations.insert_knot(volume, [None, None, knot], [0, 0, 1])
    if volume.knotvector_u != original_u or volume.knotvector_v != original_v:
        raise RuntimeError("M3 refinement unexpectedly changed a tangential knot vector")
    return volume


analysis_volume = _refine_analysis_volume()
analysis_knotvectors = (
    list(analysis_volume.knotvector_u),
    list(analysis_volume.knotvector_v),
    list(analysis_volume.knotvector_w),
)


def _nonzero_spans(knotvector):
    unique = np.unique(np.asarray(knotvector, dtype=float))
    return np.column_stack((unique[:-1], unique[1:]))[
        np.diff(unique) > 32.0 * np.finfo(float).eps
    ]


_spans_u, _spans_v, _spans_w = map(_nonzero_spans, analysis_knotvectors)
element_shape = (len(_spans_u), len(_spans_v), len(_spans_w))
n_elements = int(np.prod(element_shape))
if element_shape != (17, 13, 4) or n_elements != 884:
    raise RuntimeError(f"Unexpected M3 element shape: {element_shape}")


def element_id_from_indices(eu, ev, ew):
    if not (0 <= eu < element_shape[0] and 0 <= ev < element_shape[1] and 0 <= ew < element_shape[2]):
        raise IndexError("IGA element index is outside element_shape")
    return (eu * element_shape[1] + ev) * element_shape[2] + ew


def element_indices_from_id(element_id):
    if not 0 <= element_id < n_elements:
        raise IndexError("IGA element_id is outside [0, n_elements)")
    eu, remainder = divmod(int(element_id), element_shape[1] * element_shape[2])
    ev, ew = divmod(remainder, element_shape[2])
    return eu, ev, ew


element_indices = np.asarray(list(np.ndindex(element_shape)), dtype=np.int32)
element_bounds = np.empty((n_elements, 3, 2))
for element_id, (eu, ev, ew) in enumerate(element_indices):
    element_bounds[element_id] = (_spans_u[eu], _spans_v[ev], _spans_w[ew])


def _build_topology():
    neighbors = np.full((n_elements, 6), -1, dtype=np.int32)
    tags = np.full((n_elements, 6), INTERIOR, dtype=np.uint8)
    n_u, n_v, n_w = element_shape
    for element_id, (eu, ev, ew) in enumerate(element_indices):
        if eu > 0:
            neighbors[element_id, 0] = element_id_from_indices(eu - 1, ev, ew)
        else:
            neighbors[element_id, 0] = element_id_from_indices(n_u - 1, ev, ew)
            tags[element_id, 0] = PERIODIC_U
        if eu + 1 < n_u:
            neighbors[element_id, 1] = element_id_from_indices(eu + 1, ev, ew)
        else:
            neighbors[element_id, 1] = element_id_from_indices(0, ev, ew)
            tags[element_id, 1] = PERIODIC_U

        if ev > 0:
            neighbors[element_id, 2] = element_id_from_indices(eu, ev - 1, ew)
        else:
            tags[element_id, 2] = STELLARATOR_V_MINUS
        if ev + 1 < n_v:
            neighbors[element_id, 3] = element_id_from_indices(eu, ev + 1, ew)
        else:
            tags[element_id, 3] = STELLARATOR_V_PLUS

        if ew > 0:
            neighbors[element_id, 4] = element_id_from_indices(eu, ev, ew - 1)
        else:
            tags[element_id, 4] = CURRENT_SHELL_INNER
        if ew + 1 < n_w:
            neighbors[element_id, 5] = element_id_from_indices(eu, ev, ew + 1)
        else:
            tags[element_id, 5] = CURRENT_SHELL_OUTER
    return neighbors, tags


element_neighbors, element_face_tags = _build_topology()
element_centers_parametric = element_bounds.mean(axis=2)


def _basis_matrix(parameters, knotvector, degree, derivative=0):
    n_control = len(knotvector) - degree - 1
    spline = BSpline(knotvector, np.eye(n_control), degree, extrapolate=False)
    return np.asarray(spline(parameters, nu=derivative))


_degrees = tuple(int(value) for value in current_shell_degrees)
_n_u = analysis_volume.ctrlpts_size_u
_n_v = analysis_volume.ctrlpts_size_v
_n_w = analysis_volume.ctrlpts_size_w
_homogeneous_controls = np.asarray(analysis_volume.ctrlptsw).reshape(
    _n_w, _n_u, _n_v, 4
).transpose(1, 2, 0, 3)


def _evaluate_parametric_geometry(parametric_points, inverse=False):
    points = np.asarray(parametric_points, dtype=float)
    if points.ndim == 1:
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Parametric points must have shape (n, 3)")
    if not np.isfinite(points).all():
        raise ValueError("Parametric points must be finite")
    if np.any(points < -1.0e-14) or np.any(points > 1.0 + 1.0e-14):
        raise ValueError("Parametric points must lie in [0, 1]^3")

    basis = []
    derivatives = []
    for direction in range(3):
        basis.append(
            _basis_matrix(points[:, direction], analysis_knotvectors[direction], _degrees[direction])
        )
        derivatives.append(
            _basis_matrix(
                points[:, direction], analysis_knotvectors[direction], _degrees[direction], 1
            )
        )

    weighted_xyz = _homogeneous_controls[..., :3]
    weights = _homogeneous_controls[..., 3]
    homogeneous_xyz = np.einsum(
        "ni,nj,nk,ijkc->nc", basis[0], basis[1], basis[2], weighted_xyz, optimize=True
    )
    weight = np.einsum(
        "ni,nj,nk,ijk->n", basis[0], basis[1], basis[2], weights, optimize=True
    )
    if not np.isfinite(weight).all() or np.any(weight == 0.0):
        raise ValueError("NURBS weight denominators must be finite and nonzero")
    physical = homogeneous_xyz / weight[:, None]

    tangents = []
    for direction in range(3):
        active = [basis[0], basis[1], basis[2]]
        active[direction] = derivatives[direction]
        derivative_xyz = np.einsum(
            "ni,nj,nk,ijkc->nc", *active, weighted_xyz, optimize=True
        )
        derivative_weight = np.einsum(
            "ni,nj,nk,ijk->n", *active, weights, optimize=True
        )
        tangents.append(
            (derivative_xyz - physical * derivative_weight[:, None]) / weight[:, None]
        )
    jacobian = np.stack(tangents, axis=2)
    determinant = np.linalg.det(jacobian)
    if not (np.isfinite(physical).all() and np.isfinite(jacobian).all()
            and np.isfinite(determinant).all()) or np.any(determinant == 0.0):
        raise ValueError("Geometry must be finite with a nonzero Jacobian determinant")
    # Keep det DF signed (negative for this geometry) for future Piola maps.
    result = {
        "parametric_points": points,
        "physical_points": physical,
        "jacobian_parametric_to_physical": jacobian,
        "det_jacobian_parametric": determinant,
    }
    if inverse:
        result["inverse_jacobian"] = np.linalg.inv(jacobian)
    return result


def evaluate_element_geometry(element_id, parent_points):
    """Map parent points in [-1,1]^3 through one knot-span IGA element."""

    if not 0 <= element_id < n_elements:
        raise IndexError("IGA element_id is outside [0, n_elements)")
    parent = np.asarray(parent_points, dtype=float)
    if parent.ndim == 1:
        parent = parent[None, :]
    if parent.ndim != 2 or parent.shape[1] != 3:
        raise ValueError("parent_points must have shape (n, 3)")
    if not np.isfinite(parent).all():
        raise ValueError("parent_points must be finite")
    if np.any(parent < -1.0 - 1.0e-14) or np.any(parent > 1.0 + 1.0e-14):
        raise ValueError("parent_points must lie in [-1, 1]^3")

    bounds = element_bounds[element_id]
    half_width = 0.5 * (bounds[:, 1] - bounds[:, 0])
    midpoint = 0.5 * (bounds[:, 1] + bounds[:, 0])
    parametric = midpoint + parent * half_width
    result = _evaluate_parametric_geometry(parametric, inverse=True)
    jacobian_parent = result["jacobian_parametric_to_physical"] * half_width[None, None, :]
    determinant_parent = np.linalg.det(jacobian_parent)
    if not np.isfinite(determinant_parent).all() or np.any(determinant_parent == 0.0):
        raise ValueError("Parent-to-physical Jacobian determinant must be finite and nonzero")
    result.update(
        {
            "parent_points": parent,
            "jacobian_parent_to_physical": jacobian_parent,
            "det_jacobian_parent": determinant_parent,
        }
    )
    return result


element_centers_physical = _evaluate_parametric_geometry(element_centers_parametric)[
    "physical_points"
]

_parent_corners = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
)
element_corners_physical = np.empty((n_elements, 8, 3))
for _element_id in range(n_elements):
    element_corners_physical[_element_id] = evaluate_element_geometry(
        _element_id, _parent_corners
    )["physical_points"]


def _active_control_indices(bounds, knotvector, degree, n_control):
    midpoint = 0.5 * (bounds[0] + bounds[1])
    span = min(np.searchsorted(knotvector, midpoint, side="right") - 1, n_control - 1)
    return np.arange(span - degree, span + 1)


# Positive NURBS weights make each element lie in its active control-point
# convex hull, which gives a conservative box for the complete curved element.
element_bounding_boxes = np.empty((n_elements, 2, 3))
for _element_id in range(n_elements):
    _indices_u = _active_control_indices(
        element_bounds[_element_id, 0], analysis_knotvectors[0], _degrees[0], _n_u
    )
    _indices_v = _active_control_indices(
        element_bounds[_element_id, 1], analysis_knotvectors[1], _degrees[1], _n_v
    )
    _indices_w = _active_control_indices(
        element_bounds[_element_id, 2], analysis_knotvectors[2], _degrees[2], _n_w
    )
    _local_homogeneous = _homogeneous_controls[
        np.ix_(_indices_u, _indices_v, _indices_w)
    ]
    _local_points = (
        _local_homogeneous[..., :3] / _local_homogeneous[..., 3, None]
    ).reshape(-1, 3)
    element_bounding_boxes[_element_id, 0] = _local_points.min(axis=0)
    element_bounding_boxes[_element_id, 1] = _local_points.max(axis=0)


DEFAULT_VOLUME_QUADRATURE_ORDER = current_case().volume_quadrature_order


def build_volume_quadrature(order=DEFAULT_VOLUME_QUADRATURE_ORDER):
    """Return volume Gauss data without changing the module's default rule.

    With Q = prod(order), parent points/weights have shapes (Q, 3)/(Q,).
    Coordinates have shape (n_elements, Q, 3), all three Jacobians have
    shape (n_elements, Q, 3, 3), and determinants, weights and IDs have
    shape (n_elements, Q). Affine Jacobians are broadcast views because
    they are constant within an element. Jacobian rows are physical/output
    components and columns are parameter/input derivatives.

    The last direction varies fastest: local_qid = (qu * nv + qv) * nw + qw;
    global_qid = element_id * Q + local_qid.

    Physical weights already include abs(det DY_e) * abs(det DF): consumers
    must NOT multiply by another Jacobian. Future Piola maps must use the
    signed parametric-to-physical DF and det DF, NOT the combined DF @ DY_e.
    """
    try:
        order = tuple(order)
    except TypeError as error:
        raise ValueError("order must contain three positive integers") from error
    if len(order) != 3 or any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer)) or value <= 0
        for value in order
    ):
        raise ValueError("order must contain three positive integers")
    order = tuple(int(value) for value in order)
    rules = [np.polynomial.legendre.leggauss(value) for value in order]
    indices = np.asarray(list(np.ndindex(order)), dtype=int)
    parent = np.column_stack([rules[d][0][indices[:, d]] for d in range(3)])
    weights = np.prod([rules[d][1][indices[:, d]] for d in range(3)], axis=0)
    count = len(parent)
    point_shape = (n_elements, count)
    half_widths = 0.5 * (element_bounds[:, :, 1] - element_bounds[:, :, 0])
    affine = half_widths[:, :, None] * np.eye(3)[None, :, :]
    data = {
        "gauss_order": order,
        "gauss_points_per_element": count,
        "total_gauss_points": n_elements * count,
        "gauss_parent_points": parent,
        "gauss_parent_weights": weights,
        "parent_to_parametric_jacobians": np.broadcast_to(
            affine[:, None], point_shape + (3, 3)
        ),
        "det_parent_to_parametric": np.broadcast_to(
            np.prod(half_widths, axis=1)[:, None], point_shape
        ),
    }
    geometry_fields = {
        "gauss_parametric_points": ("parametric_points", (3,)),
        "gauss_physical_points": ("physical_points", (3,)),
        "jacobians_parametric_to_physical": ("jacobian_parametric_to_physical", (3, 3)),
        "det_jacobians_parametric_to_physical": ("det_jacobian_parametric", ()),
        "jacobians_parent_to_physical": ("jacobian_parent_to_physical", (3, 3)),
        "det_jacobians_parent_to_physical": ("det_jacobian_parent", ()),
    }
    for name, (_, shape) in geometry_fields.items():
        data[name] = np.empty(point_shape + shape)
    for element_id in range(n_elements):
        result = evaluate_element_geometry(element_id, parent)
        for name, (key, _) in geometry_fields.items():
            data[name][element_id] = result[key]
    data["gauss_parametric_weights"] = weights * np.abs(data["det_parent_to_parametric"])
    data["gauss_physical_weights"] = data["gauss_parametric_weights"] * np.abs(
        data["det_jacobians_parametric_to_physical"]
    )
    if any(not np.isfinite(value).all() for value in data.values()
           if isinstance(value, np.ndarray)):
        raise ValueError("Volume quadrature data must be finite")
    if np.any(data["det_parent_to_parametric"] <= 0.0):
        raise ValueError("Parametric element measures must be positive")
    if np.any(data["gauss_physical_weights"] <= 0.0):
        raise ValueError("Physical quadrature weights must be positive")
    data["gauss_element_ids"] = np.broadcast_to(
        np.arange(n_elements, dtype=np.int64)[:, None], point_shape
    )
    data["gauss_local_ids"] = np.broadcast_to(np.arange(count, dtype=np.int64), point_shape)
    data["gauss_global_ids"] = np.arange(n_elements * count, dtype=np.int64).reshape(point_shape)
    return data


# Publish the formal 4x4x3 rule. Other builder calls return independent data.
_volume_quadrature = build_volume_quadrature()
globals().update(_volume_quadrature)
if (gauss_order != DEFAULT_VOLUME_QUADRATURE_ORDER
        or gauss_points_per_element != int(np.prod(DEFAULT_VOLUME_QUADRATURE_ORDER))
        or total_gauss_points != n_elements * gauss_points_per_element):
    raise RuntimeError("Unexpected default M3 volume quadrature point count")
element_volumes = gauss_physical_weights.sum(axis=1)
element_characteristic_sizes = np.cbrt(element_volumes)


def integrate_analysis_volume(quadrature_order=None):
    """Return the domain volume; the default reuses the formal Gauss weights.

    Explicit isotropic orders use the same core builder without replacing public arrays.
    Physical weights already contain both absolute Jacobian determinants.
    """
    if quadrature_order is None:
        return float(gauss_physical_weights.sum())
    order = ((quadrature_order,) * 3
             if isinstance(quadrature_order, (int, np.integer)) else quadrature_order)
    data = build_volume_quadrature(order=order)
    return float(data["gauss_physical_weights"].sum())


__all__ = [
    "analysis_volume",
    "analysis_knotvectors",
    "element_shape",
    "n_elements",
    "element_indices",
    "element_bounds",
    "element_neighbors",
    "element_face_tags",
    "element_centers_parametric",
    "element_centers_physical",
    "element_corners_physical",
    "element_bounding_boxes",
    "element_volumes",
    "element_characteristic_sizes",
    "geometry_orientation",
    "evaluate_element_geometry",
    "element_id_from_indices",
    "element_indices_from_id",
    "integrate_analysis_volume",
    "build_volume_quadrature",
    "DEFAULT_VOLUME_QUADRATURE_ORDER",
    "INTERIOR",
    "PERIODIC_U",
    "STELLARATOR_V_MINUS",
    "STELLARATOR_V_PLUS",
    "CURRENT_SHELL_INNER",
    "CURRENT_SHELL_OUTER",
    "FACE_TAG_NAMES",
] + list(_volume_quadrature)
