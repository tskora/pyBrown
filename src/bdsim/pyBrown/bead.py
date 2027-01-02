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

"""Represent spherical particles and compute pair geometry in a cubic periodic cell.

Coordinates and radii are in Å. In this module a *pointer* is a Cartesian
displacement vector. The vector for the ordered pair ``(i, j)`` points
from bead ``i`` towards bead ``j``. The matrix routines evaluate all such
vectors in C and return NumPy arrays in the supplied bead order.

For example, the nearest image of the second bead is 2 Å to the right
of the first, although their stored coordinates differ by −8 Å.

>>> from pyBrown.bead import Bead, pointer, compute_pointer_pbc_matrix
>>> pair = [Bead([4., 0., 0.], 0.5), Bead([-4., 0., 0.], 0.5)]
>>> pointer(*pair).tolist()
[-8.0, 0.0, 0.0]
>>> rij = compute_pointer_pbc_matrix(pair, 10.)
>>> rij.shape, rij[0, 1].tolist()
((2, 2, 3), [2.0, 0.0, 0.0])
"""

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
	"""Pack all centers into an aligned float64 array with three columns, including for an empty list."""

	return np.asarray([b.r for b in beads], dtype=np.float64).reshape(len(beads), 3)

#-------------------------------------------------------------------------------

class Bead():
	"""Store the position, hydrodynamic size and interaction parameters of a sphere.

	:param coords: Three Cartesian coordinates in Å. Supply floats for dynamics
	    because translations update the array in place and preserve its dtype.
	:param float hydrodynamic_radius: Radius in Å used for mobility, hard-sphere
	    contacts and wall tests. Stored as ``a``.
	:param str label: Species name used by reaction and immobilization rules.
	:param hard_core_radius: Radius in Å used in the Lennard-Jones mixing rule
	    and as the material radius in :ref:`colloid`. Defaults to the hydrodynamic radius.
	:param float epsilon_LJ: Lennard-Jones energy parameter in the selected energy unit.
	:param bool mobile: Whether the bead can move under translation.
	:param bead_id: Identifier used by structure records to refer to this bead.
	:param float charge: Signed charge in elementary charge units for
	    :ref:`debye-huckel`. Fractional charges are allowed. Defaults to zero.

	The center is stored in ``r``. The lists ``bonded_with`` and ``angled_with``
	hold partner IDs. The corresponding parameters live in ``bonded_how`` and
	``angled_how``. A bond can be recorded on either partner. Cosine angles
	have separate coefficients (see :meth:`add_cosine_angle`). The first
	bead of an ordered quartet owns its ``dihedrals`` (see :meth:`add_dihedral`).
	See :func:`pyBrown.input.read_str_file` for the structure-file conventions.
	"""

	def __init__(self, coords, hydrodynamic_radius, label = "XXX", hard_core_radius = None, epsilon_LJ = 0.0, mobile = True, bead_id = None, charge = 0.0):

		self.r = np.array(coords)
		self.a = hydrodynamic_radius
		self.label = label
		self.mobile = mobile
		self.hard_core_radius = hard_core_radius if hard_core_radius is not None else self.a
		self.epsilon_LJ = epsilon_LJ
		self.charge = charge
		self.bead_id = bead_id

		self.bonded_with = []
		self.bonded_how = {}

		self.angled_with = []
		self.angled_how = {}
		self.cosine_angles = {}

		self.dihedrals = {}

	def __setstate__(self, state):
		"""Restore a bead, preserving the original interaction types of older checkpoints."""
		self.__dict__.update(state)
		self.__dict__.setdefault("charge", 0.0)
		self.__dict__.setdefault("cosine_angles", {})
		self.__dict__.setdefault("dihedrals", {})

	def add_cosine_angle(self, id2, id3, angle, force_constant):
		"""Add a restraint on the cosine of the angle at bead 2.

		:param id2: ID of the vertex. This bead object is the first endpoint.
		:param id3: ID of the other endpoint.
		:param angle: Equilibrium angle in degrees, from 0 to 180.
		:param force_constant: Coefficient in the selected energy unit.

		The equilibrium cosine is computed once. Repeated terms add, including
		when the same triplet also has a harmonic angle. See :ref:`cosine-angle`.
		"""
		ids = (self.bead_id, id2, id3)
		if None in ids or len(set(ids)) != 3:
			raise ValueError("A cosine angle requires three distinct bead IDs")
		if not 0 <= angle <= 180:
			raise ValueError("The equilibrium angle must be between 0 and 180 degrees")
		if not math.isfinite(force_constant):
			raise ValueError("The cosine angle coefficient must be finite")
		cos0 = 0.0 if angle == 90.0 else math.cos(math.radians(angle))
		self.cosine_angles.setdefault((id2, id3), []).append((cos0, force_constant))

	def add_dihedral(self, id2, id3, id4, force_constant, angle, multiplicity=None):
		"""Append a torsion about the directed bond from bead 2 to bead 3.

		:param id2: ID of the second bead. This bead object is the first.
		:param id3: ID of the third bead.
		:param id4: ID of the last bead.
		:param force_constant: Harmonic stiffness in energy per radian squared,
		    or periodic amplitude in the selected energy unit.
		:param angle: Equilibrium angle (harmonic) or phase (periodic) in degrees.
		:param multiplicity: Positive integer for a periodic term. Leave unset
		    for a harmonic term.

		One tuple of partner IDs selects a list of terms. Each entry holds the
		coefficient, multiplicity and angle in radians. Adding another term
		preserves all previous entries. See :ref:`dihedrals` for the conventions.
		"""
		partners = (id2, id3, id4)
		if None in (self.bead_id, *partners) or len({self.bead_id, *partners}) != 4:
			raise ValueError("A dihedral requires four distinct bead IDs")
		if not math.isfinite(angle) or not math.isfinite(force_constant):
			raise ValueError("Dihedral angles and coefficients must be finite")
		if multiplicity is not None and (isinstance(multiplicity, bool) or
				not isinstance(multiplicity, (int, np.integer)) or multiplicity < 1):
			raise ValueError("Dihedral multiplicity must be a positive integer")
		term = (force_constant, multiplicity, math.radians(math.remainder(angle, 360.0)))
		self.dihedrals.setdefault(partners, []).append(term)

	#-------------------------------------------------------------------------------

	def translate(self, vector):
		"""Add a Cartesian displacement to a mobile bead in place.

		:param vector: Three displacement components in Å.
		:returns: ``None``. Fixed beads keep their position. Call :meth:`keep_in_box`
		    separately to wrap the center into the periodic cell.
		"""

		if self.mobile: self.r += vector

	#-------------------------------------------------------------------------------

	def translate_and_check_for_plane_crossing(self, vector, planes):
		r"""Apply a translation and test whether a surface point crossed a wall.

		For each plane, compare the sides occupied by the two points
		:math:`\mathbf r \pm a\mathbf n` before and after the move. Supply unit
		normals so these points lie on the surface. The test uses unwrapped
		positions and the strict positive side of each plane.

		:param vector: Cartesian displacement in Å.
		:param planes: Iterable of :class:`~pyBrown.plane.Plane` objects.
		:returns: ``True`` if either point changed side for any plane. The caller
		    decides whether to undo the translation.
		"""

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
		"""Wrap each center coordinate into :math:`[-L/2,L/2)` in place.

		:param float box_length: Positive edge length :math:`L` in Å.
		"""

		for i in range(3):
			while self.r[i] < -box_length / 2:
				self.r[i] += box_length
			while self.r[i] >= box_length / 2:
				self.r[i] -= box_length

	#-------------------------------------------------------------------------------

	def is_there_bond_between(self, bead):
		"""Check both partners' bond lists for the other bead's identifier.

		:param bead: Second :class:`Bead` in the pair.
		:returns: A Boolean indicating whether either list contains the bond.
		"""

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
	"""Return the unwrapped vector from ``bead1`` to ``bead2`` in Å.

	For a pair straddling a periodic boundary use :func:`pointer_pbc`.
	"""

	return bead2.r - bead1.r

#-------------------------------------------------------------------------------

def pole_pointer(bead1, bead2, bead3):
	"""Return the vector from the forward pole of ``bead2`` to ``bead3``.

	The pole lies one hydrodynamic radius beyond the second center in
	the direction from ``bead1`` to ``bead2``. The first two centers must
	be distinct. All coordinates are taken as supplied.
	"""

	shift = bead2.r - bead1.r

	shift *= bead2.a / np.linalg.norm(shift)

	return bead3.r - bead2.r - shift

#-------------------------------------------------------------------------------

def pointer_pbc(bead1, bead2, box_size):
	"""Return the minimum-image displacement from ``bead1`` to ``bead2`` in Å.

	:param float box_size: Positive edge length of the cubic cell in Å.
	:returns: A three-component vector. The scalar wrapping loops resolve
	    half-box ties towards :math:`+L/2`.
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
	"""Wrap the vector returned by :func:`pole_pointer` into the nearest image.

	:param float box_size: Positive cubic cell edge in Å.

	Choose consistent images for the first two beads. The pole orientation
	is constructed from their stored coordinates before wrapping the result.
	"""

	r = pole_pointer(bead1, bead2, bead3)

	for i in range(3):
		while r[i] >= box_size/2:
			r[i] -= box_size
		while r[i] <= -box_size/2:
			r[i] += box_size

	return r

#-------------------------------------------------------------------------------

def angle_pbc(r12, r23):
	"""Measure the angle at the middle bead of a three-bead chain in degrees.

	:param r12: Nonzero displacement from bead 1 to bead 2.
	:param r23: Nonzero displacement from bead 2 to bead 3.
	:returns: Angle between ``-r12`` and ``r23``, in the range 0 to 180.
	    Both vectors must already refer to the intended periodic images.
	"""

	dist12 = math.sqrt( r12[0]*r12[0] + r12[1]*r12[1] + r12[2]*r12[2] )

	dist23 = math.sqrt( r23[0]*r23[0] + r23[1]*r23[1] + r23[2]*r23[2] )

	return np.rad2deg( np.arccos( -( r12[0]*r23[0] + r12[1]*r23[1] + r12[2]*r23[2] ) / dist12 / dist23 ) )

#-------------------------------------------------------------------------------

def _dihedral_geometry(a, b, c):
	"""Return the signed angle in radians and the two unnormalized plane normals."""
	n1 = np.cross(a, b)
	n2 = np.cross(b, c)
	b2 = b @ b
	# Detect zero bonds and numerically collinear triples independently of scale.
	tol = (32 * np.finfo(float).eps)**2 * b2
	if n1 @ n1 <= tol * (a @ a) or n2 @ n2 <= tol * (c @ c):
		raise ValueError("Undefined dihedral: zero-length bond or collinear triple")
	# b_hat . (n1 x n2) = |b| a . n2. Both atan2 arguments share |n1||n2|.
	phi = math.atan2(math.sqrt(b2) * (a @ n2), n1 @ n2)
	return phi, n1, n2


def dihedral_pbc(r12, r23, r34):
	"""Return the signed torsion in degrees using three consecutive bond vectors.

	The input vectors point from 1 to 2, 2 to 3 and 3 to 4. Each must
	already use the intended periodic image. Zero denotes cis. Positive
	rotation follows the right-hand rule about the directed 2 to 3 axis.
	The two representations of trans, −180° and +180°, are equivalent.

	:raises ValueError: A bond vanishes or a triple is collinear.

	>>> from pyBrown.bead import dihedral_pbc
	>>> dihedral_pbc([0., -1., 0.], [1., 0., 0.], [0., 0., 1.])
	90.0
	"""
	a, b, c = (np.asarray(r, dtype=float) for r in (r12, r23, r34))
	return math.degrees(_dihedral_geometry(a, b, c)[0])

#-------------------------------------------------------------------------------

def compute_pointer_pbc_matrix(beads, box_length):
	"""Compute minimum-image vectors for every pair in a single bead list.

	:param beads: Sequence of :class:`Bead` objects in the required matrix order.
	:param float box_length: Positive cubic cell edge in Å.
	:returns: A float64 array of shape ``(N, N, 3)``. Entry ``[i, j]`` points
	    from bead ``i`` to the nearest image of bead ``j``. The diagonal is
	    zero and opposite entries are negatives, including at a half-box tie.

	Recompute this snapshot after a translation before using it for forces
	or a new mobility evaluation. See :mod:`pyBrown.diffusion`.
	"""

	N = len(beads)
	r = _positions(beads)
	# The C routine does not write the diagonal.
	rij = np.zeros((N, N, 3), dtype=np.float64)
	lib.pointer_pbc_matrix(r, N, box_length, rij)
	return rij

#-------------------------------------------------------------------------------

def compute_pointer_immobile_pbc_matrix(mobile_beads, immobile_beads, box_length):
	"""Compute rectangular geometry for mobile–fixed pairs.

	:param mobile_beads: Ordered list of the ``M`` moving particles.
	:param immobile_beads: Ordered list of the ``K`` fixed particles.
	:param float box_length: Positive cubic cell edge in Å.
	:returns: A float64 array of shape ``(M, K, 3)`` in Å. Entry ``[i, j]``
	    points from mobile row ``i`` to fixed column ``j``. Negate the entry
	    for the reverse direction.
	"""

	N_mob = len(mobile_beads)
	N_immob = len(immobile_beads)
	r_mob = _positions(mobile_beads)
	r_immob = _positions(immobile_beads)
	rik = np.empty((N_mob, N_immob, 3), dtype=np.float64)
	lib.pointer_immobile_pbc_matrix(r_mob, r_immob, N_mob, N_immob, box_length, rik)
	return rik

#-------------------------------------------------------------------------------

def distance(bead1, bead2):
	"""Return the Euclidean center distance in Å using the two stored positions."""

	r = pointer(bead1, bead2)

	return math.sqrt( r[0]*r[0] + r[1]*r[1] + r[2]*r[2] )

#-------------------------------------------------------------------------------

def distance_pbc(bead1, bead2, box_size):
	"""Return the norm of :func:`pointer_pbc` in a cubic cell of edge ``box_size``."""

	r = pointer_pbc(bead1, bead2, box_size)

	return math.sqrt( r[0]*r[0] + r[1]*r[1] + r[2]*r[2] )

#-------------------------------------------------------------------------------

def pole_distance_pbc(bead1, bead2, bead3, box_size):
	"""Return the pole-to-center distance in Å using :func:`pole_pointer_pbc`."""

	r = pole_pointer_pbc(bead1, bead2, bead3, box_size)

	return math.sqrt( r[0]*r[0] + r[1]*r[1] + r[2]*r[2] )

#-------------------------------------------------------------------------------

def overlap(bead1, bead2):
	"""Test whether two spheres touch or overlap using their stored centers and hydrodynamic radii."""

	return distance(bead1, bead2) <= bead1.a + bead2.a

#-------------------------------------------------------------------------------

def overlap_pbc(bead1, bead2, box_size, epsilon = 0.0):
	r"""Test the minimum-image center distance against the contact cutoff.

	:param float box_size: Positive cubic cell edge in Å.
	:param float epsilon: Extra surface gap in Å. Positive values keep the
	    spheres farther apart. Negative values allow some penetration.
	:returns: Whether :math:`r_{12}\leq a_1+a_2+\epsilon`. Equality counts
	    as overlap. This pair test does not consult the bond lists.
	"""

	dist = distance_pbc(bead1, bead2, box_size)

	return dist <= bead1.a + bead2.a + epsilon

#-------------------------------------------------------------------------------

def build_connection_matrix(beads):
	"""Mark the pairs excluded from hard-sphere checks and reflections.

	:param beads: Full bead list, including fixed particles.
	:returns: Symmetric integer array of shape ``(N, N)`` with ones for
	    bonded pairs and pairs of two fixed beads. Rebuild the mask when
	    mobility or connectivity changes.
	"""

	connection_matrix = np.zeros((len(beads), len(beads)), dtype=np.intc)
	# Independent mobile spheres have no exclusions. Avoid a quadratic
	# Python loop at startup while retaining the same writable C mask.
	if all(b.mobile and not b.bonded_with for b in beads):
		return connection_matrix

	for i in range(len(beads)):

		for j in range(len(beads)):

			if beads[i].is_there_bond_between(beads[j]): connection_matrix[i][j] = connection_matrix[j][i] = 1

			if not (beads[i].mobile or beads[j].mobile): connection_matrix[i][j] = connection_matrix[j][i] = 1

	return connection_matrix

#-------------------------------------------------------------------------------

def _overlaps_at(q, radii, length, gap, connections, overlap_list):
	"""Use the same endpoint test for resampling and post-reflection checks."""
	if overlap_list is not None:
		return overlap_list._search(q, radii, length, gap, connections) == 1
	return lib.check_overlaps(q, radii, len(q), length, gap, connections) == 1


def check_overlaps(beads, box_length, overlap_treshold, connection_matrix, overlap_list=None):
	"""Stop at the first non-excluded pair at or inside the contact cutoff.

	:param beads: All beads in the same order used to build the mask.
	:param float box_length: Positive cubic cell edge in Å.
	:param float overlap_treshold: Signed surface gap in Å. This spelling
	    matches the input keyword. The cutoff is inclusive.
	:param connection_matrix: C-int mask from :func:`build_connection_matrix`.
	:param overlap_list: Optional :class:`~pyBrown.neighbor_list.OverlapList`
	    validated at the current coordinates on every attempt.
	:returns: Whether any eligible pair satisfies the :func:`overlap_pbc` test.
	:raises ValueError: The mask does not contain ``N*N`` values.
	:raises TypeError: Its dtype differs from ``numpy.intc``.
	"""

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
	return _overlaps_at(r, a, box_length, overlap_treshold, connections, overlap_list)

#-------------------------------------------------------------------------------

def get_bead_with_id(beads, bead_id):
	"""Return the first list index whose ``bead_id`` matches, or ``None`` if absent.

	Use the result to index the same list. IDs from a structure file need
	not be consecutive or coincide with indices in a mobile subset.
	"""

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
	"""Check that the loaded native library exports the contact search.

	:raises RuntimeError: Rebuild and reinstall ``libpyBrown`` before using
	    ``collision_method="reflect"`` if the required symbol is absent.
	"""
	if _first_contact is None:
		raise RuntimeError("Rebuild and reinstall libpyBrown for collision_method='reflect'")


def _reflect_remaining(step, diffusion, mobile, i, j, normal):
	r"""Reflect the unused displacement in place along the diffusion-weighted normal.

	For the contact normal :math:`g` in mobile coordinates and the remaining
	step :math:`u`, apply

	.. math::

	   u' = u - 2Dg\,\frac{g^\mathsf{T}u}{g^\mathsf{T}Dg}.

	Only the contacting mobile particles contribute blocks to :math:`g`.
	A dense :math:`D` can transmit the impulse to every mobile particle.
	The index map assigns fixed particles the sentinel ``-1``.
	"""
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
                        displacement, diffusion, max_events, overlap_list=None):
	"""Trace a proposed step through sequential hard-sphere contacts under PBC.

	:param beads: Full list of beads at the start of the proposal.
	:param mobile_indices: Indices of the ``M`` mobile beads in displacement order.
	:param connections: Full exclusion mask from :func:`build_connection_matrix`.
	:param float box_length: Positive cubic cell edge in Å.
	:param float gap: Extra distance added to the sum of radii in Å.
	:param displacement: Proposed displacement in Å with ``3M`` components.
	:param diffusion: Length-``3M`` diagonal or dense ``(3M, 3M)`` diffusion
	    matrix frozen at the start of the move.
	:param int max_events: Maximum number of contacts to resolve in this call.
	:param overlap_list: Optional :class:`~pyBrown.neighbor_list.OverlapList`.
	    Each segment is bounded separately, including after a reflection.
	    A long segment can fall back to a full scan without a new draw.
	:returns: New unwrapped mobile coordinates of shape ``(M, 3)`` in Å.
	    The input coordinates and proposed displacement stay unchanged.
	:raises ValueError: Dimensions or numerical inputs are invalid, a segment
	    is excessive or diffusion along the contact normal is nonpositive.
	:raises RuntimeError: The library lacks contact support, the event limit
	    is exceeded or a reflected path ends in an unresolved overlap.

	The C kernel finds the earliest approaching contact along each segment.
	Python advances to that event and reflects the unused proposal along
	:math:`Dg`, with :math:`g` the contact normal in mobile coordinates.
	No new random numbers are drawn. See :ref:`sphere-reflections` for the
	finite-step limitations.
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
		if overlap_list is None:
			found = _first_contact(q, step, radii, connections, n, box_length, gap, hit)
		else:
			found = overlap_list._search(q, radii, box_length, gap, connections, step, hit)
		if found:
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
	if events and _overlaps_at(q, radii, box_length, gap, connections, overlap_list):
		raise RuntimeError("Unresolved overlap after sphere reflection")
	return q[indices]
