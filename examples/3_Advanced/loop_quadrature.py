"""Uniform quadrature on the closed QA target loop, with no repeated endpoint."""
from __future__ import annotations

import numpy as np

DEFAULT_LOOP_POINTS = 128


def _point_count(points):
    if isinstance(points, (bool, np.bool_)) or not isinstance(points, (int, np.integer)) or points < 4:
        raise ValueError('Loop quadrature needs an integer point count of at least four')
    return int(points)


def loop_quadrature_metadata(points=DEFAULT_LOOP_POINTS):
    """Describe the unit-parameter-period trapezoidal rule used for Ampere's law."""
    return {'rule': 'periodic_trapezoidal', 'points': _point_count(points),
            'endpoint_included': False, 'parameter_interval': [0., 1.]}


def periodic_target_loop(surface, points=DEFAULT_LOOP_POINTS):
    """Preserve the repository target curve and sample t=j/N on [0,1).

    Mean(B(gamma(t)) dot gamma'(t)) integrates over the unit parameter
    period. gamma' already includes the curve metric and full-period factor.
    """
    from simsopt.geo import CurveRZFourier
    from simsopt.util.permanent_magnet_helper_functions import make_curve_at_theta0
    
    count = _point_count(points)
    template = make_curve_at_theta0(surface, count)
    loop = CurveRZFourier(np.arange(count, dtype=float)/count,
                         surface.ntor+1, nfp=surface.nfp,
                         stellsym=surface.stellsym)
    loop.x = template.x.copy()
    return loop