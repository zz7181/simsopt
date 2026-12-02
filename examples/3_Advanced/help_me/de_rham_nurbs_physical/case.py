"""Explicit, validated inputs for the supported plasma-boundary cases."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
QA_BOUNDARY = (ROOT / 'inputs/input.LandremanPaul2021_QA').resolve()
QH_BOUNDARY = (ROOT / '../../../tests/test_files/input.20210406-01-002-nfp4_QH_000_000240').resolve()
QI_BOUNDARY = (ROOT / '../../../tests/test_files/input.QI_nfp2').resolve()
_CASE_GEOMETRY = {
    QA_BOUNDARY: ('qa', .275, .145, 32),
    QH_BOUNDARY: ('qh', .075, .10, 128),
    QI_BOUNDARY: ('qi', .15, .20, 128),
}


@dataclass(frozen=True)
class CaseConfig:
    """Physical targets and a verified shell configuration for one boundary."""

    plasma_file: Path
    kappa: float
    output_dir: Path = ROOT / 'qa_nurbs_output'
    nphi: int = 32
    ntheta: int = 32
    shell_offset: float = .275
    shell_thickness: float = .145
    volume_quadrature_order: tuple[int, int, int] = (4, 4, 3)
    b_B_raw: Any = None
    I_target_A: float = 5.0e5
    sigma: float = 1.0
    magnetic_scale: float = 1.0
    current_scale: float = 1.0
    observation_block_size: int = 256
    element_block_size: int = 32
    loop_observation_block_size: int = 32

    @property
    def case_name(self) -> str:
        """Short result prefix for the selected supported equilibrium."""
        try:
            return _CASE_GEOMETRY[Path(self.plasma_file).resolve()][0]
        except KeyError as error:
            raise ValueError('Supported QA, QH, and QI boundary models require a known plasma_file') from error

    @property
    def ampere_loop_samples(self) -> int:
        """Legacy closed-loop sample count, including its duplicate endpoint."""
        try:
            return _CASE_GEOMETRY[Path(self.plasma_file).resolve()][3]
        except KeyError as error:
            raise ValueError('Supported QA, QH, and QI boundary models require a known plasma_file') from error

    def validate(self) -> CaseConfig:
        """Fail before imports if a requested setting would be ignored by M0--M3."""
        boundary = Path(self.plasma_file).resolve()
        if boundary not in _CASE_GEOMETRY:
            raise ValueError('Supported QA, QH, and QI boundary models require a known plasma_file; '
                             'the requested boundary would otherwise be ignored')
        if not boundary.is_file():
            raise FileNotFoundError(f'Boundary file is missing: {boundary}')
        _, offset, thickness, _ = _CASE_GEOMETRY[boundary]
        fixed = {'nphi': 32, 'ntheta': 32, 'shell_offset': offset,
                 'shell_thickness': thickness, 'volume_quadrature_order': (4, 4, 3)}
        for name, expected in fixed.items():
            if getattr(self, name) != expected:
                raise ValueError(f'{name}={getattr(self, name)!r} differs from the '
                                 f'currently supported M0--M3 value {expected!r}')
        for name in ('kappa', 'sigma', 'I_target_A'):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.shape != () or not np.isfinite(value) or (name != 'I_target_A' and value < 0):
                raise ValueError(f'{name} must be a finite scalar'
                                 + (' >= 0' if name != 'I_target_A' else ''))
        for name in ('magnetic_scale', 'current_scale'):
            value = np.asarray(getattr(self, name), dtype=np.float64)
            if value.shape != () or not np.isfinite(value) or value != 1.0:
                raise ValueError(f'{name} must equal 1 in this physical objective')
        if self.b_B_raw is not None:
            values = np.asarray(self.b_B_raw, dtype=np.float64)
            if values.shape != (self.nphi*self.ntheta,) or not np.isfinite(values).all():
                raise ValueError(f'b_B_raw must have shape ({self.nphi*self.ntheta},) and be finite')
        return self
