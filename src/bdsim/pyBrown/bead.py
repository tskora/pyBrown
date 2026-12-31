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
import math
import numpy as np

from ctypes.util import find_library

lib_name = "pyBrown"
lib_path = find_library(lib_name)
lib = ctypes.cdll.LoadLibrary( lib_path )

# NumPy owns the buffers; ctypes validates their dtype, layout and alignment.
# The C routines consume them synchronously and never retain the pointers.
_double_input = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
_double_output = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
_int_input = np.ctypeslib.ndpointer(dtype=np.intc, flags=('C_CONTIGUOUS', 'ALIGNED'))

lib.pointer_pbc_matrix.argtypes = [_double_input, ctypes.c_int, ctypes.c_double, _double_output]
lib.pointer_pbc_matrix.restype = None
lib.pointer_immobile_pbc_matrix.argtypes = [_double_input, _double_input, ctypes.c_int, ctypes.c_int, ctypes.c_double, _double_output]
lib.pointer_immobile_pbc_matrix.restype = None
lib.check_overlaps.argtypes = [_double_input, _double_input, ctypes.c_int, ctypes.c_double, ctypes.c_double, _int_input]
lib.check_overlaps.restype = ctypes.c_int


def _positions(beads):

	return np.asarray([b.r for b in beads], dtype=np.float64).reshape(len(beads), 3)

#-------------------------------------------------------------------------------

class Bead():
	"""This is a class representing spherical beads used in Brownian and Stokesian
	dynamics simulations. First and foremost, it contains geometric parameters of the
	bead -- the position of its center and its hydrodynamic radius. Apart from that,
	bead's label (name) is present there as well. Finally, bead parametrization with
	respect to Lennard-Jones interaction potential is contained -- Lennard-Jones energy
	and radius. Energy units are declared independently in input ``.json`` file.

	:param r: cartesian coordinates of the bead center
	:type r: class: `numpy.ndarray(3)`
	:param a: hydrodynamic radius
	:type a: `float`
	:param label: bead label
	:type label: `string`
	:param mobile: switching on/off mobility of the bead
	:type mobile: `bool`
	:param hard_core_radius: Lennard-Jones radius: for two interacting particles
							 the potential crosses :math:`0` for separation equal to
							 sum of their Lennard-Jones (hard core) radii.
	:type hard_core_radius: `float`
	:param epsilon_LJ: Lennard-Jones energy: for two interacting particles the
					   depth of the potential (in case of using both LJ6 and LJ12 terms)
					   is equal to geometric mean of their Lennard-Jones energies.
	:type epsilon_LJ: `float`

	Constructor method

	:param coords: cartesian coordinates of the bead center
	:type coords: `[float, float, float]`
	:param hydrodynamic_radius: hydrodynamic radius
	:type hydrodynamic_radius: `float`
	:param label: bead label, defaults to `"XXX"`
	:type label: `string`
	:param hard_core_radius: radius used in computing Lennard-Jones
							 potential, defaults to `hydrodynamic_radius`
	:type hard_core_radius: `float`
	:param epsilon_LJ: energy of Lennard-Jones interaction (for two beads
					   interaction energy is a geometric mean of their Lennard-Jones
					   energies), defaults to `0.0`
	:type epsilon_LJ: `float`
	:param mobile: switching on/off mobility of the bead, defaults to `True`
	:type mobile: `bool`
	"""

	def __init__(self, coords, hydrodynamic_radius, label = "XXX", hard_core_radius = None, epsilon_LJ = 0.0, mobile = True, bead_id = None):

		self.r = np.array(coords)
		self.a = hydrodynamic_radius
		self.label = label
		self.mobile = mobile
		self.hard_core_radius = hard_core_radius if hard_core_radius is not None else self.a
		self.epsilon_LJ = epsilon_LJ
		self.bead_id = bead_id

		self.bonded_with = []
		self.bonded_how = {}

		self.angled_with = []
		self.angled_how = {}

	#-------------------------------------------------------------------------------

	def translate(self, vector):
		"""Moves a bead by the provided vector.
		
		:param vector: translation vector
		:type vector: class: `numpy.ndarray(3)`
		"""

		if self.mobile: self.r += vector

	#-------------------------------------------------------------------------------

	def translate_and_check_for_plane_crossing(self, vector, planes):

		r0 = np.array( [self.r[0], self.r[1], self.r[2]] )

		self.translate(vector)

		r1 = np.array( [self.r[0], self.r[1], self.r[2]] )

		for plane in planes:

			r0f = r0 + self.a*plane.normal_vector

			r0b = r0 - self.a*plane.normal_vector

			r1f = r1 + self.a*plane.normal_vector

			r1b = r1 - self.a*plane.normal_vector

			f0f = np.dot( plane.normal_vector, (r0f - plane.plane_point) ) > 0.0

			f0b = np.dot( plane.normal_vector, (r0b - plane.plane_point) ) > 0.0

			f1f = np.dot( plane.normal_vector, (r1f - plane.plane_point) ) > 0.0

			f1b = np.dot( plane.normal_vector, (r1b - plane.plane_point) ) > 0.0

			if f0f == f1f and f0b == f1b: continue

			else: return True

		return False

	#-------------------------------------------------------------------------------

	def keep_in_box(self, box_length):
		"""Moves the bead into the box if it is outside of it by using a combination of
		translations parallel to the box sides and with length of a box length. Box's interior
		lies between `-box_length/2` and `box_length/2`.
		
		:param box_length: simulation box length
		:type box_length: `float`
		"""

		for i in range(3):
			while self.r[i] < -box_length / 2:
				self.r[i] += box_length
			while self.r[i] >= box_length / 2:
				self.r[i] -= box_length

	#-------------------------------------------------------------------------------

	def is_there_bond_between(self, bead):

		return ( bead.bead_id in self.bonded_with or self.bead_id in bead.bonded_with  )

	#-------------------------------------------------------------------------------

	def __str__(self):

		if self.mobile: mobile_string = "mobile"
		else: mobile_string = "immobile"

		return "{}: {}, radius = {}, {}".format(self.label, self.r, self.a, mobile_string)

	#-------------------------------------------------------------------------------

	def __repr__(self):

		return self.__str__()

	#-------------------------------------------------------------------------------

	def __eq__(self, p):

		if isinstance( p, Bead ):
			return ( np.all( self.r == p.r ) ) and ( self.a == p.a )
		return False

#-------------------------------------------------------------------------------

def pointer(bead1, bead2):

	return bead2.r - bead1.r

#-------------------------------------------------------------------------------

def pole_pointer(bead1, bead2, bead3):

	shift = bead2.r - bead1.r

	shift *= bead2.a / np.linalg.norm(shift)

	return bead3.r - bead2.r - shift

#-------------------------------------------------------------------------------

def pointer_pbc(bead1, bead2, box_size):
	"""Computes the voctor pointing from `bead1` to `bead2` (its closest translational replica)
	
	:param bead1: bead from which the vector points
	:type bead1: class: `pyBrown.bead.Bead`
	:param bead2: bead to which the vector points
	:type bead2: class: `pyBrown.bead.Bead`
	:param box_size: simulation box length
	:type box_size: `float`
	
	:return: pointing vector
	:rtype: class: `numpy.ndarray(3)`
	"""

	r = pointer(bead1, bead2)

	for i in range(3):
		while r[i] >= box_size/2:
			r[i] -= box_size
		while r[i] <= -box_size/2:
			r[i] += box_size

	return r

#-------------------------------------------------------------------------------

def pole_pointer_pbc(bead1, bead2, bead3, box_size):

	r = pole_pointer(bead1, bead2, bead3)

	for i in range(3):
		while r[i] >= box_size/2:
			r[i] -= box_size
		while r[i] <= -box_size/2:
			r[i] += box_size

	return r

#-------------------------------------------------------------------------------

def angle_pbc(r12, r23):

	dist12 = math.sqrt( r12[0]*r12[0] + r12[1]*r12[1] + r12[2]*r12[2] )

	dist23 = math.sqrt( r23[0]*r23[0] + r23[1]*r23[1] + r23[2]*r23[2] )

	return np.rad2deg( np.arccos( -( r12[0]*r23[0] + r12[1]*r23[1] + r12[2]*r23[2] ) / dist12 / dist23 ) )

#-------------------------------------------------------------------------------

def compute_pointer_pbc_matrix(beads, box_length):

	N = len(beads)
	r = _positions(beads)
	# The C routine does not write the diagonal.
	rij = np.zeros((N, N, 3), dtype=np.float64)
	lib.pointer_pbc_matrix(r, N, box_length, rij)
	return rij

#-------------------------------------------------------------------------------

def compute_pointer_immobile_pbc_matrix(mobile_beads, immobile_beads, box_length):

	N_mob = len(mobile_beads)
	N_immob = len(immobile_beads)
	r_mob = _positions(mobile_beads)
	r_immob = _positions(immobile_beads)
	rik = np.empty((N_mob, N_immob, 3), dtype=np.float64)
	lib.pointer_immobile_pbc_matrix(r_mob, r_immob, N_mob, N_immob, box_length, rik)
	return rik

#-------------------------------------------------------------------------------

def distance(bead1, bead2):

	r = pointer(bead1, bead2)

	return math.sqrt( r[0]*r[0] + r[1]*r[1] + r[2]*r[2] )

#-------------------------------------------------------------------------------

def distance_pbc(bead1, bead2, box_size):
	"""Computes the distance between `bead1` and `bead2` (its closest translational replica)

	:param bead1: bead
	:type bead1: class: `pyBrown.bead.Bead`
	:param bead2: bead
	:type bead2: class: `pyBrown.bead.Bead`
	:param box_size: simulation box length
	:type box_size: `float`

	:return: distance
	:rtype: `float`
	"""

	r = pointer_pbc(bead1, bead2, box_size)

	return math.sqrt( r[0]*r[0] + r[1]*r[1] + r[2]*r[2] )

#-------------------------------------------------------------------------------

def pole_distance_pbc(bead1, bead2, bead3, box_size):

	r = pole_pointer_pbc(bead1, bead2, bead3, box_size)

	return math.sqrt( r[0]*r[0] + r[1]*r[1] + r[2]*r[2] )

#-------------------------------------------------------------------------------

def overlap(bead1, bead2):

	return distance(bead1, bead2) <= bead1.a + bead2.a

#-------------------------------------------------------------------------------

def overlap_pbc(bead1, bead2, box_size, epsilon = 0.0):
	"""Checks if there is an overlap between `bead1` and `bead2` (its closest translational replica)
	
	:param bead1: bead
	:type bead1: class: `pyBrown.bead.Bead`
	:param bead2: bead
	:type bead2: class: `pyBrown.bead.Bead`
	:param box_size: simulation box length
	:type box_size: `float`

	:return: do beads overlap?
	:rtype: `bool`
	"""

	dist = distance_pbc(bead1, bead2, box_size)

	return dist <= bead1.a + bead2.a + epsilon

#-------------------------------------------------------------------------------

def build_connection_matrix(beads):

	connection_matrix = np.zeros((len(beads), len(beads)), dtype = np.int32)

	for i in range(len(beads)):

		for j in range(len(beads)):

			if beads[i].is_there_bond_between(beads[j]): connection_matrix[i][j] = connection_matrix[j][i] = 1

			if not (beads[i].mobile or beads[j].mobile): connection_matrix[i][j] = connection_matrix[j][i] = 1

	return connection_matrix

#-------------------------------------------------------------------------------

def check_overlaps(beads, box_length, overlap_treshold, connection_matrix):

	N = len(beads)
	r = _positions(beads)
	a = np.fromiter((b.a for b in beads), dtype=np.float64, count=N)
	connections = np.asarray(connection_matrix)
	if connections.size != N*N:
		raise ValueError("connection_matrix must contain N*N entries")
	if connections.dtype != np.dtype(np.intc):
		raise TypeError("connection_matrix must have the dtype of C int (np.intc)")
	# Usually the existing matrix already satisfies these requirements (no copy).
	connections = np.require(connections, requirements=['C', 'A'])
	return lib.check_overlaps(r, a, N, box_length, overlap_treshold, connections) == 1

#-------------------------------------------------------------------------------

def get_bead_with_id(beads, bead_id):

	for i in range(len(beads)):

		if beads[i].bead_id == bead_id: return i

	return None

#-------------------------------------------------------------------------------

_first_contact = getattr(lib, "first_sphere_contact", None)
if _first_contact is not None:
	_first_contact.argtypes = [_double_input, _double_input, _double_input, _int_input,
	                           ctypes.c_int, ctypes.c_double, ctypes.c_double, _double_output]
	_first_contact.restype = ctypes.c_int


def require_reflection_library():
	"""Check for the swept-sphere kernel before opening output files."""
	if _first_contact is None:
		raise RuntimeError("Rebuild and reinstall libpyBrown for collision_method='reflect'")


def _reflect_remaining(step, diffusion, mobile, i, j, normal):
	"""Reflect in diffusion-scaled coordinates using the sparse contact normal."""
	# g has +normal at i, -normal at j and no entries for fixed spheres.
	# Compute Dg from at most six columns. Dense HI can move other beads too.
	dg = np.zeros_like(step)
	speed = 0.
	for bead, sign in ((i, 1.), (j, -1.)):
		k = mobile[bead]
		if k < 0:
			continue
		index = slice(3*k, 3*k+3)
		speed += sign * (normal @ step[index])
		if diffusion.ndim == 1:
			dg[index] = sign * diffusion[index] * normal
		else:
			dg += sign * (diffusion[:, index] @ normal)

	rate = 0.
	for bead, sign in ((i, 1.), (j, -1.)):
		k = mobile[bead]
		if k >= 0:
			rate += sign * (normal @ dg[3*k:3*k+3])
	if not np.isfinite(rate) or rate <= 0.:
		raise ValueError("Nonpositive diffusion along the contact normal")
	step -= (2.*speed/rate)*dg


def reflect_sphere_step(beads, mobile_indices, connections, box_length, gap,
                        displacement, diffusion, max_events):
	"""Return final mobile positions after sequential hard-sphere reflections.

	Each collision reflects the unspent displacement using the diffusion
	matrix at the beginning of the step. Fixed beads and excluded pairs
	use the same conventions as check_overlaps. No bead is modified here.
	"""
	require_reflection_library()
	n = len(beads)
	q = np.array([b.r for b in beads], dtype=np.float64).reshape(n, 3)
	radii = np.fromiter((b.a for b in beads), dtype=np.float64, count=n)
	indices = np.asarray(mobile_indices, dtype=np.intp)
	connections = np.require(connections, dtype=np.intc, requirements=['C', 'A'])
	remaining = np.array(displacement, dtype=np.float64, copy=True).reshape(-1)
	if connections.shape != (n, n) or remaining.size != 3*len(indices):
		raise ValueError("Inconsistent particle or displacement dimensions")
	if not np.isfinite(box_length) or box_length <= 0. or not np.isfinite(gap):
		raise ValueError("Reflections require a positive finite box length and a finite gap")
	if not np.isfinite(q).all() or not np.isfinite(radii).all() or (radii <= 0.).any():
		raise ValueError("Reflections require finite positions and positive radii")
	if len(indices) == 0:
		return q[indices]
	mobile = np.full(n, -1, dtype=np.intp)
	mobile[indices] = np.arange(len(indices))
	step = np.zeros_like(q)
	hit = np.empty(6)
	events = 0
	while True:
		# Split unusually long paths without splitting the stochastic time step.
		speed = np.max(np.abs(remaining))
		if not np.isfinite(speed):
			raise ValueError("Non-finite displacement during reflection")
		fraction = 1. if speed <= box_length/2 else (box_length/2)/speed
		if fraction < 1.e-6:
			raise ValueError("Excessive displacement during reflection, reduce the time step")
		step[indices] = (remaining*fraction).reshape(-1, 3)
		if _first_contact(q, step, radii, connections, n, box_length, gap, hit):
			if events >= max_events:
				raise RuntimeError("Maximum number of sphere reflections exceeded")
			q += hit[0]*step
			remaining *= 1. - fraction*hit[0]
			_reflect_remaining(remaining, diffusion, mobile, int(hit[1]), int(hit[2]), hit[3:])
			events += 1
		else:
			q += step
			if fraction == 1.:
				break
			remaining *= 1. - fraction
	if events and lib.check_overlaps(q, radii, n, box_length, gap, connections):
		raise RuntimeError("Unresolved overlap after sphere reflection")
	return q[indices]
