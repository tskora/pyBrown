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
	# The indices depend only on particle count, never on particle positions.
	# One bounded cache avoids repeated mask/index allocations at every step.
	indices = np.triu_indices(n=N, k=1)
	for index in indices:
		index.flags.writeable = False
	return indices


def _pair_inputs(beads, pointers):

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

	N = len(beads)
	a, p = _pair_inputs(beads, pointers)
	# The C kernel leaves some entries (e.g. off-diagonal self terms) untouched.
	M = np.zeros((3*N, 3*N), dtype=np.float64)
	lib.RPY_M_matrix(a, p, N, M)
	return M

#-------------------------------------------------------------------------------

def RPY_Smith_M_matrix(beads, pointers, box_length, alpha, m, n):

	N = len(beads)
	a, p = _pair_inputs(beads, pointers)
	M = np.zeros((3*N, 3*N), dtype=np.float64)
	lib.RPY_Smith_M_matrix(a, p, box_length, alpha, m, n, N, M)
	return M

#-------------------------------------------------------------------------------

def validate_beenakker_parameters(box_length, alpha, m, n):

	for name, x in (("box_length", box_length), ("ewald_alpha", alpha)):
		if not isinstance(x, (int, float, np.integer, np.floating)) or isinstance(x, bool) or not np.isfinite(x) or x <= 0:
			raise ValueError(f"{name} must be finite and positive for Beenakker RPY")
	for name, x in (("ewald_real", m), ("ewald_imag", n)):
		if not isinstance(x, (int, np.integer)) or isinstance(x, bool) or not 0 <= x < np.iinfo(np.intc).max:
			raise ValueError(f"{name} must be a nonnegative integer in C int range")


def RPY_Beenakker_M_matrix(beads, pointers, box_length, alpha, m, n):
	"""Periodic RPY mobility at unit viscosity, using Beenakker (1986), Eqs. (4)-(6).

	The zero wave vector is omitted. The splitting parameter is alpha / box_length.
	Real and reciprocal sums span [-m, m] and [-n, n] along each axis.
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

	N = len(beads)
	a, p = _pair_inputs(beads, pointers)
	# The C kernel accumulates with +=, so zero initialization is essential.
	M = np.zeros((3*N, 3*N), dtype=np.float64)
	lib.JO_R_lubrication_correction_matrix(a, p, N, lubrication_cutoff, int(bool(cichocki_correction)), M)
	return M

#-------------------------------------------------------------------------------