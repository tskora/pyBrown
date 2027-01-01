# pyBrown is a Brownian and Stokesian dynamics simulation tool
# Copyright (C) 2021  Tomasz Skora (tskora@ichf.edu.pl)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see https://www.gnu.org/licenses.

r"""Construct translational mobility and resistance matrices using ``libpyBrown``.

All functions use the input bead order. For :math:`N` beads, matrix
block ``[3*i:3*i+3, 3*j:3*j+3]`` couples the three components of beads
``i`` and ``j``. Supply a snapshot from
:func:`pyBrown.bead.compute_pointer_pbc_matrix` for the same coordinates
and ordering. The Python wrapper packs each distinct pair once.

The RPY functions return **mobility at unit viscosity**. The Jeffrey–Onishi
functions return **resistance at unit viscosity**. For radii and lengths
in Å, viscosity :math:`\eta` in poise and thermal energy in J,
:class:`pyBrown.box.Box` converts the far-field result to diffusion in
Å²/ps using :math:`D_\mathrm{ff}=k_\mathrm{B}T\,10^{19} M/\eta`.
For lubrication the resistance correction is added before inversion.

A single isolated bead has three identical self-mobilities. The following
check uses the free-space kernel.

>>> import numpy as np
>>> from pyBrown.bead import Bead, compute_pointer_pbc_matrix
>>> from pyBrown.diffusion import RPY_M_matrix
>>> spheres = [Bead([0., 0., 0.], 2.)]
>>> p = compute_pointer_pbc_matrix(spheres, 30.)
>>> M = RPY_M_matrix(spheres, p)
>>> np.testing.assert_allclose(M, np.eye(3) / (6 * np.pi * 2.))

See :ref:`native-kernels` for array layout and buffer ownership.
"""

import ctypes
from functools import lru_cache
import numpy as np

from ctypes.util import find_library

lib_name = "pyBrown"
lib_path = find_library(lib_name)
lib = ctypes.cdll.LoadLibrary( lib_path )

# NumPy owns the buffers; ctypes validates their dtype, layout and alignment.
# The C routines consume them synchronously and never retain the pointers.
_double_input = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
_double_output = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))

lib.RPY_M_matrix.argtypes = [_double_input, _double_input, ctypes.c_int, _double_output]
lib.RPY_M_matrix.restype = None
lib.RPY_Smith_M_matrix.argtypes = [_double_input, _double_input, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, _double_output]
lib.RPY_Smith_M_matrix.restype = None
# Keep the existing modes usable with older installations of the C library.
_beenakker = getattr(lib, "RPY_Beenakker_M_matrix", None)
if _beenakker is not None:
	_beenakker.argtypes = [_double_input, _double_input, ctypes.c_double, ctypes.c_double,
	                       ctypes.c_int, ctypes.c_int, ctypes.c_int, _double_output]
	_beenakker.restype = ctypes.c_int
lib.JO_2B_R_matrix.argtypes = [ctypes.c_double]*5 + [_double_output]
lib.JO_2B_R_matrix.restype = None
lib.JO_R_lubrication_correction_matrix.argtypes = [_double_input, _double_input, ctypes.c_int, ctypes.c_double, ctypes.c_int, _double_output]
lib.JO_R_lubrication_correction_matrix.restype = None


@lru_cache(maxsize=1)
def _small_pair_indices(N):
	"""Cache the read-only upper-triangle indices for one particle count at a time."""
	# The indices depend only on particle count, never on particle positions.
	# One bounded cache avoids repeated mask/index allocations at every step.
	indices = np.triu_indices(n=N, k=1)
	for index in indices:
		index.flags.writeable = False
	return indices


def _pair_inputs(beads, pointers):
	"""Pack radii and negated strict upper-triangle vectors for the native routines.

	For ``i < j`` the packed vector is ``-pointers[i, j]``. Negation acts on
	an advanced-indexing copy. Forces and reactions can still use the
	original pointer array later in the same step.

	:returns: Contiguous float64 buffers with shapes ``(N,)`` and
	    ``(N * (N - 1) // 2, 3)``.
	:raises ValueError: The input array does not have shape ``(N, N, 3)``.
	"""

	N = len(beads)
	a = np.fromiter((b.a for b in beads), dtype=np.float64, count=N)
	pointers = np.asarray(pointers)
	if pointers.shape != (N, N, 3):
		raise ValueError("pointers must have shape (N, N, 3)")
	# Preserve the original sign and pair order expected by the C kernels.
	if N <= 512:
		# Advanced indexing already produces an independent writable array.
		# Negate that copy in place; never mutate the original PBC matrix.
		p = pointers[_small_pair_indices(N)]
		np.negative(p, out=p)
	else:
		# Avoid retaining O(N^2) indices for large simulations.
		p = -pointers[np.triu_indices(n=N, k=1)]
	p = np.require(p, dtype=np.float64, requirements=['C', 'A'])
	return a, p

#-------------------------------------------------------------------------------

def RPY_M_matrix(beads, pointers):
	r"""Compute the free-space Rotne–Prager–Yamakawa (RPY) mobility for the supplied pairs.

	:param beads: Sequence of spheres with positive hydrodynamic radii in Å.
	:param pointers: Displacements in Å with shape ``(N, N, 3)``. Minimum-image
	    vectors give the nearest-image approximation used by ``rpy``.
	:returns: Symmetric ``(3N, 3N)`` mobility at unit viscosity.

	The self block is :math:`I/(6\pi a_i)`. Pair blocks distinguish separated,
	partially overlapping and fully contained spheres. Each pair contributes
	once. To include a periodic lattice sum, call :func:`RPY_Smith_M_matrix`
	or :func:`RPY_Beenakker_M_matrix`.
	"""

	N = len(beads)
	a, p = _pair_inputs(beads, pointers)
	# The C kernel leaves some entries (e.g. off-diagonal self terms) untouched.
	M = np.zeros((3*N, 3*N), dtype=np.float64)
	lib.RPY_M_matrix(a, p, N, M)
	return M

#-------------------------------------------------------------------------------

def RPY_Smith_M_matrix(beads, pointers, box_length, alpha, m, n):
	r"""Compute periodic RPY mobility with the Smith convention used by ``rpy_smith``.

	:param beads: Ordered spheres with radii in Å.
	:param pointers: Minimum-image displacements in Å with shape ``(N, N, 3)``.
	:param float box_length: Positive cubic cell edge in Å.
	:param float alpha: Positive dimensionless Ewald splitting parameter.
	:param int m: Real-space cutoff on the sum of absolute lattice indices.
	:param int n: Reciprocal-space cutoff on the sum of absolute lattice indices.
	:returns: Dense ``(3N, 3N)`` mobility at unit viscosity.

	For instance, real-space terms obey :math:`|i|+|j|+|k|\le m`.
	The Beenakker kernel uses different summation domains. Check convergence
	for each implementation separately when choosing finite cutoffs.
	"""

	N = len(beads)
	a, p = _pair_inputs(beads, pointers)
	M = np.zeros((3*N, 3*N), dtype=np.float64)
	lib.RPY_Smith_M_matrix(a, p, box_length, alpha, m, n, N, M)
	return M

#-------------------------------------------------------------------------------

def validate_beenakker_parameters(box_length, alpha, m, n):
	"""Check the scalar arguments before passing them to the Beenakker kernel.

	:param float box_length: Finite positive cubic cell edge in Å.
	:param float alpha: Finite positive dimensionless splitting parameter.
	:param int m: Nonnegative real-space cutoff.
	:param int n: Nonnegative reciprocal-space cutoff.
	:raises ValueError: A length or splitting parameter is invalid, or a cutoff
	    is outside the supported C integer range. Booleans are rejected.
	"""

	for name, x in (("box_length", box_length), ("ewald_alpha", alpha)):
		if not isinstance(x, (int, float, np.integer, np.floating)) or isinstance(x, bool) or not np.isfinite(x) or x <= 0:
			raise ValueError(f"{name} must be finite and positive for Beenakker RPY")
	for name, x in (("ewald_real", m), ("ewald_imag", n)):
		if not isinstance(x, (int, np.integer)) or isinstance(x, bool) or not 0 <= x < np.iinfo(np.intc).max:
			raise ValueError(f"{name} must be a nonnegative integer in C int range")


def RPY_Beenakker_M_matrix(beads, pointers, box_length, alpha, m, n):
	r"""Compute periodic RPY mobility using Beenakker (1986), Eqs. (4)–(6).

	:param beads: Ordered spheres with finite positive radii in Å.
	:param pointers: Minimum-image displacements in Å with shape ``(N, N, 3)``.
	:param float box_length: Cubic cell edge :math:`L` in Å.
	:param float alpha: Dimensionless splitting parameter. The inverse length
	    used in the Ewald sum is :math:`\alpha/L`.
	:param int m: Real-space index limit along each axis, from ``-m`` to ``m``.
	:param int n: Reciprocal-space limit along each axis, from ``-n`` to ``n``.
	:returns: Dense ``(3N, 3N)`` mobility at unit viscosity.
	:raises ValueError: Invalid radii, geometry shape or Ewald parameters.
	:raises RuntimeError: The installed library lacks the Beenakker kernel.
	:raises MemoryError: Allocation of the reciprocal lattice failed.

	The zero wave vector is omitted. For a nonzero net force this convention
	corresponds to a compensating background. Overlap regularization applies
	to the free-space part only. See :ref:`beenakker` for a convergence example.
	"""

	validate_beenakker_parameters(box_length, alpha, m, n)
	if _beenakker is None:
		raise RuntimeError("Rebuild and reinstall libpyBrown to enable rpy_beenakker")
	N = len(beads)
	a, p = _pair_inputs(beads, pointers)
	if not np.all(np.isfinite(a) & (a > 0)):
		raise ValueError("Beenakker RPY requires finite positive hydrodynamic radii")
	M = np.empty((3*N, 3*N), dtype=np.float64)
	if _beenakker(a, p, box_length, alpha, m, n, N, M):
		raise MemoryError("Cannot allocate the Beenakker reciprocal lattice")
	return M

#-------------------------------------------------------------------------------

def JO_2B_R_matrix(beadi, beadj):
	"""Evaluate the Jeffrey–Onishi translational resistance of one isolated pair.

	:param beadi: First sphere, occupying rows and columns 0 through 2.
	:param beadj: Second sphere, occupying rows and columns 3 through 5.
	:returns: Symmetric ``(6, 6)`` resistance at unit viscosity, expanded
	    from the 18 independent entries produced by the native routine.

	This call uses the stored Cartesian separation directly. Choose the
	intended images before calling it. The surface gap must be strictly
	positive because the resistance contains logarithms singular at contact.
	"""

	rx = beadj.r[0] - beadi.r[0]
	ry = beadj.r[1] - beadi.r[1]
	rz = beadj.r[2] - beadi.r[2]
	# JO writes exactly 18 independent entries, expanded into the 6x6 matrix below.
	my_arr = np.empty(18, dtype=np.float64)
	lib.JO_2B_R_matrix(beadi.a, beadj.a, rx, ry, rz, my_arr)

	R = np.zeros((6,6))

	R[0][0] = my_arr[0]
	R[1][1] = my_arr[1]
	R[2][2] = my_arr[2]
	R[0][1] = R[1][0] = my_arr[3]
	R[0][2] = R[2][0] = my_arr[4]
	R[1][2] = R[2][1] = my_arr[5]
	R[3][3] = my_arr[6]
	R[4][4] = my_arr[7]
	R[5][5] = my_arr[8]
	R[3][4] = R[4][3] = my_arr[9]
	R[3][5] = R[5][3] = my_arr[10]
	R[4][5] = R[5][4] = my_arr[11]
	R[3][0] = R[0][3] = my_arr[12]
	R[4][1] = R[1][4] = my_arr[13]
	R[5][2] = R[2][5] = my_arr[14]
	R[4][0] = R[0][4] = R[3][1] = R[1][3] = my_arr[15]
	R[5][0] = R[0][5] = R[3][2] = R[2][3] = my_arr[16]
	R[5][1] = R[1][5] = R[4][2] = R[2][4] = my_arr[17]

	return R

#-------------------------------------------------------------------------------

def JO_R_lubrication_correction_matrix(beads, pointers, lubrication_cutoff, cichocki_correction):
	"""Assemble the pairwise near-field correction to the far-field resistance.

	:param beads: Ordered spheres with hydrodynamic radii in Å.
	:param pointers: Minimum-image displacements in Å with shape ``(N, N, 3)``.
	:param float lubrication_cutoff: Inclusive upper bound on the dimensionless
	    gap :math:`(r_{ij}-a_i-a_j)/(a_i+a_j)`.
	:param bool cichocki_correction: Project each pair contribution onto relative
	    motion so that translating the two beads together gives no correction.
	:returns: Dense ``(3N, 3N)`` resistance increment at unit viscosity.

	For each included pair the kernel subtracts the inverse two-bead RPY
	mobility from the Jeffrey–Onishi resistance. This subtraction removes the
	pair contribution already represented by the far field. The global
	resistance is formed separately by :class:`pyBrown.box.Box`.

	.. warning::

	   Keep the spheres strictly separated. The cutoff controls the largest
	   gap included and supplies no regularization at zero gap.
	"""

	N = len(beads)
	a, p = _pair_inputs(beads, pointers)
	# The C kernel accumulates with +=, so zero initialization is essential.
	M = np.zeros((3*N, 3*N), dtype=np.float64)
	lib.JO_R_lubrication_correction_matrix(a, p, N, lubrication_cutoff, int(bool(cichocki_correction)), M)
	return M

#-------------------------------------------------------------------------------