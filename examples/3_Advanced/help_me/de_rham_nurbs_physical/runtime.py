"""One-case context for legacy geometry kernels that publish import-time data."""
from __future__ import annotations

from .case import CaseConfig


_active_case: CaseConfig | None = None


def _geometry_key(case: CaseConfig) -> tuple:
    return (case.plasma_file.resolve(), case.nphi, case.ntheta,
            case.shell_offset, case.shell_thickness,
            case.volume_quadrature_order)


def configure_case(case: CaseConfig) -> None:
    """Set the boundary and shell inputs before importing geometry kernels."""
    global _active_case
    case.validate()
    if _active_case is not None and _geometry_key(_active_case) != _geometry_key(case):
        raise RuntimeError('Geometry kernels are already initialized for another case; '
                           'run each geometry case in a fresh Python process')
    _active_case = case


def current_case() -> CaseConfig:
    if _active_case is None:
        raise RuntimeError('Call configure_case(case) before importing geometry kernels')
    return _active_case
