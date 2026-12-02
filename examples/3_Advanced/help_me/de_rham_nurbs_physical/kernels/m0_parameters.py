"""Initial plasma boundary for the active analysis case, with no file output."""
from simsopt.geo import SurfaceRZFourier

from ..runtime import current_case


_case = current_case()
nphi = _case.nphi
ntheta = _case.ntheta
surface_filename = _case.plasma_file.resolve()
s = SurfaceRZFourier.from_vmec_input(
    surface_filename, range='half period', nphi=nphi, ntheta=ntheta)
