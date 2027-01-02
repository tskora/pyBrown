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

r"""Evaluate forces and energies for the current bead geometry.

Pair callbacks receive the vector from the first bead to the second.
They return the **force on the first bead**. With this choice of direction,
a radial potential :math:`U(r)` gives :math:`F_1=U'(r)\,\hat r_{12}`.
The accumulator adds the opposite force to the second bead when it moves.

All distances are in Å. Callback energies use the selected energy unit
and forces use that unit per Å. The driver converts the summed forces
to J/Å in :class:`pyBrown.box.Box`. The helpers at the end of this module
convert energies per molecule as well as arrays of force components.

.. rubric:: A stretched bond

A spring stretched from 2 Å to 3 Å with force constant 4 pulls bead
1 along the positive x axis. Store the bond parameters on one endpoint.

>>> import numpy as np
>>> from pyBrown.bead import Bead, compute_pointer_pbc_matrix
>>> from pyBrown.interactions import Interactions, harmonic_bond_force, harmonic_bond_energy
>>> a = Bead([0., 0., 0.], 0.5, bead_id=10)
>>> b = Bead([3., 0., 0.], 0.5, bead_id=20)
>>> a.bonded_with.append(20)
>>> a.bonded_how[20] = [2., 4.]
>>> spring = Interactions(harmonic_bond_force, harmonic_bond_energy, bonded=True)
>>> F = np.zeros(6)
>>> rij = compute_pointer_pbc_matrix([a, b], 30.)
>>> energy = spring.compute_forces_and_energy([a, b], rij, F)
>>> float(energy), F.tolist()
(2.0, [4.0, 0.0, 0.0, -4.0, 0.0, 0.0])
"""

import importlib
import math
import numpy as np
import sys
import warnings
from scipy.constants import elementary_charge, epsilon_0

from pyBrown.bead import _positions, _dihedral_geometry, angle_pbc, get_bead_with_id, pointer_pbc
from pyBrown.colloid import sphere_terms as _sphere_terms
from pyBrown.input import (colloid_options, debye_huckel_options, lj_cutoff_options, lj_gauss_options,
                           validate_lj_cutoff, verlet_skin, wca_prefactor)
from pyBrown.neighbor_list import VerletList

#-------------------------------------------------------------------------------

class Interactions():
	"""Pair a force callback with its energy callback and select which beads to visit.

	:param force_function: Callable returning three components for one bead
	    or a pair, nine for a bonded angle, or twelve for a bonded quartet.
	:param energy_function: Callable accepting the same arguments and returning
	    the scalar energy of one term.
	:param dict auxiliary_force_parameters: Extra arguments passed by keyword
	    to both callbacks.
	:param bool bonded: Read the interaction partners from bead connectivity.
	    Nonbonded pairs are visited regardless of the hard-sphere exclusion mask.
	:param int how_many_body: Number of participants. Supported cases are one
	    nonbonded bead, a bonded or nonbonded pair, and bonded triplets or quartets.
	:param box_length: Cubic box length in Å for consecutive fixed beads in
	    an angle or torsion. Pair matrices have no fixed-to-fixed entries.

	See :ref:`custom-potentials` for the names and argument order of
	user-defined functions.
	"""

	def __init__(self, force_function, energy_function, auxiliary_force_parameters = {}, bonded = False, how_many_body = 2, box_length = None):

		self.force = force_function

		self.energy = energy_function

		self.auxiliary_force_parameters = auxiliary_force_parameters

		self.bonded = bonded

		self.how_many_body = how_many_body
		self.box_length = box_length

	#-------------------------------------------------------------------------------

	def compute_forces_and_energy(self, mobile_beads, pointers_mobile, F, immobile_beads = [], pointers_mobile_immobile = []):
		"""Add all contributions from this interaction to an existing force array.

		:param mobile_beads: Ordered list of the ``M`` mobile beads.
		:param pointers_mobile: Mobile-to-mobile vectors of shape ``(M, M, 3)``.
		:param F: Writable floating-point array of length ``3M``. Values already
		    present, such as the external field, are retained and incremented.
		:param immobile_beads: Ordered list of the ``K`` fixed beads.
		:param pointers_mobile_immobile: Mobile-to-fixed vectors of shape
		    ``(M, K, 3)`` when fixed beads participate.
		:returns: The summed potential energy of the visited terms. Terms
		    involving only fixed beads are omitted.
		:raises AssertionError: The force vector length differs from ``3M``.

		With :ref:`verlet`, finite-range pairs use current bead positions
		directly. The two pointer matrices may be ``None`` for these terms.
		A nonbonded pair is counted once. Cosine angles and dihedrals
		sum all terms on each ordered triplet or quartet in one visit.
		"""

		assert len(F) == 3*len(mobile_beads), 'ERROR: invalid length of force vector'

		if self.how_many_body == 1:

			if self.bonded:

				print('not implemented')

				1/0

			elif not self.bonded:

				E = self._compute_1B_nonbonded_force_and_energy(mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, F)

		if self.how_many_body == 2:

			if self.bonded:

				E = self._compute_2B_bonded_force_and_energy(mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, F)

			elif not self.bonded:

				E = self._compute_2B_nonbonded_force_and_energy(mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, F)

		if self.how_many_body in (3, 4):
			if not self.bonded:
				raise NotImplementedError("Angles and dihedrals require bonded topology")
			E = self._compute_bonded_chain(
				mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, F)

		return E

	#-------------------------------------------------------------------------------

	def _compute_1B_nonbonded_force_and_energy(self, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, F):
		"""Evaluate a single-particle potential on each mobile center."""

		E = 0.0

		for i in range(len(mobile_beads)):

			f = self._compute_1B_force(mobile_beads[i])

			F[3*i:3*(i+1)] += f

			E += self._compute_1B_energy(mobile_beads[i])

		return E

	#-------------------------------------------------------------------------------

	def _compute_2B_bonded_force_and_energy(self, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, F):
		"""Resolve each stored partner ID in the mobile and fixed lists.

		A record owned by a fixed bead needs the negative of the mobile-to-fixed
		pointer. Only the mobile side of such a pair receives a force entry.
		"""

		E = 0.0

		for i in range(len(mobile_beads)):

			beadi = mobile_beads[i]

			for idx in beadi.bonded_with:

				j = get_bead_with_id(mobile_beads, idx)

				if j is not None:

					beadj = mobile_beads[j]

					pointerij = pointers_mobile[i][j]

					f = self._compute_2B_force(beadi, beadj, pointerij)

					F[3*i:3*(i+1)] += f

					F[3*j:3*(j+1)] -= f

					E += self._compute_2B_energy(beadi, beadj, pointerij)

				else:

					j = get_bead_with_id(immobile_beads, idx)

					beadj = immobile_beads[j]

					pointerij = pointers_mobile_immobile[i][j]

					f = self._compute_2B_force(beadi, beadj, pointerij)

					F[3*i:3*(i+1)] += f

					E += self._compute_2B_energy(beadi, beadj, pointerij)

		for i in range(len(immobile_beads)):

			beadi = immobile_beads[i]

			for idx in beadi.bonded_with:

				j = get_bead_with_id(mobile_beads, idx)

				if j is not None:

					beadj = mobile_beads[j]

					pointerij = -pointers_mobile_immobile[j][i]

					f = self._compute_2B_force(beadi, beadj, pointerij)

					F[3*j:3*(j+1)] -= f

					E += self._compute_2B_energy(beadi, beadj, pointerij)

		return E

	#-------------------------------------------------------------------------------

	def _compute_2B_nonbonded_force_and_energy(self, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, F):
		"""Visit the strict lower triangle of mobile pairs, then all mobile–fixed pairs."""

		E = 0.0

		for i in range(1, len(mobile_beads)):

			beadi = mobile_beads[i]

			for j in range(i):

				beadj = mobile_beads[j]

				pointerij = pointers_mobile[i][j]

				f = self._compute_2B_force(beadi, beadj, pointerij)

				F[3*i:3*(i+1)] += f

				F[3*j:3*(j+1)] -= f

				E += self._compute_2B_energy(beadi, beadj, pointerij)

		for i in range(len(mobile_beads)):

			beadi = mobile_beads[i]

			for j in range(len(immobile_beads)):

				beadj = immobile_beads[j]

				pointerij = pointers_mobile_immobile[i][j]

				f = self._compute_2B_force(beadi, beadj, pointerij)

				F[3*i:3*(i+1)] += f

				E += self._compute_2B_energy(beadi, beadj, pointerij)

		return E

	#-------------------------------------------------------------------------------

	def _chain_partners(self, first):
		"""Select the appropriate topology for built-in or custom callbacks."""
		if self.how_many_body == 4:
			return first.dihedrals
		if self.force is cosine_angle_force:
			return first.cosine_angles
		if self.force is harmonic_angle_force or not first.cosine_angles:
			return first.angled_with
		# A custom angle is evaluated once per ordered triplet, including
		# triplets with both harmonic and cosine terms.
		triplets = dict.fromkeys(map(tuple, first.angled_with))
		triplets.update(first.cosine_angles)
		return triplets

	def _compute_bonded_chain(self, mobile_beads, immobile_beads,
			pointers_mobile, pointers_mobile_immobile, F):
		"""Visit angles or torsions and scatter only the forces on mobile beads.

		Rebuild the ID map in current mobility order. A reaction may have moved
		a bead to a different group since the previous force evaluation.
		"""
		beads = list(mobile_beads) + list(immobile_beads)
		n_mobile = len(mobile_beads)
		rows = {bead.bead_id: i for i, bead in enumerate(beads)}
		if len(rows) != len(beads):
			raise ValueError("Angles and dihedrals require unique bead IDs")
		# Older checkpoints and direct calls can supply L as a callback parameter.
		length = getattr(self, "box_length", None)
		if length is None:
			length = self.auxiliary_force_parameters.get("box_length")

		def bond_vector(i, j, mobile_row):
			if i < n_mobile:
				if j < n_mobile:
					return pointers_mobile[i][j]
				return pointers_mobile_immobile[i][j - n_mobile]
			if j < n_mobile:
				return -pointers_mobile_immobile[j][i - n_mobile]
			# Legacy custom triplet calls without a box length can only
			# reference the two images supplied relative to the mobile bead.
			if length is None and self.how_many_body == 3:
				vectors = pointers_mobile_immobile[mobile_row]
				return vectors[j - n_mobile] - vectors[i - n_mobile]
			# With PBC that difference can be off by L. Wrap the bond itself.
			if length is None or length <= 0:
				raise ValueError("A fixed-to-fixed bond requires box_length")
			return pointer_pbc(beads[i], beads[j], length)

		evaluate = self._evaluate_3B if self.how_many_body == 3 else self._evaluate_4B
		total = 0.0
		for i, first in enumerate(beads):
			for partners in self._chain_partners(first):
				try:
					indices = (i, *(rows[partner] for partner in partners))
				except KeyError as exc:
					raise ValueError(f"Unknown bonded bead ID {exc.args[0]}") from exc
				mobile_row = min(indices)
				if mobile_row >= n_mobile:
					continue
				chain = [beads[row] for row in indices]
				vectors = [bond_vector(u, v, mobile_row) for u, v in zip(indices, indices[1:])]
				forces, energy = evaluate(*chain, *vectors)
				for slot, row in enumerate(indices):
					if row < n_mobile:
						F[3*row:3*row+3] += forces[3*slot:3*slot+3]
				total += energy
		return total

	def _evaluate_3B(self, *args):
		"""Evaluate an angle on two consecutive bond vectors."""
		return self._compute_3B_force(*args), self._compute_3B_energy(*args)

	def _evaluate_4B(self, *args):
		"""Evaluate a custom force and energy on the same three bond vectors."""
		return self._compute_4B_force(*args), self._compute_4B_energy(*args)

	#-------------------------------------------------------------------------------

	def _compute_1B_force(self, bead1):
		"""Call the single-bead force with the configured keyword parameters."""

		return self.force(bead1, **self.auxiliary_force_parameters)

	#-------------------------------------------------------------------------------

	def _compute_2B_force(self, bead1, bead2, pointer):
		"""Return the pair force on bead 1 for the supplied displacement towards bead 2."""

		return self.force(bead1, bead2, pointer, **self.auxiliary_force_parameters)

	#-------------------------------------------------------------------------------

	def _compute_3B_force(self, bead1, bead2, bead3, pointer12, pointer23):
		"""Return the three ordered force triples for an angle centered on bead 2."""

		return self.force(bead1, bead2, bead3, pointer12, pointer23, **self.auxiliary_force_parameters)

	#-------------------------------------------------------------------------------

	def _compute_4B_force(self, bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34):
		"""Return four ordered force triples for a bonded quartet."""

		return self.force(bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34, **self.auxiliary_force_parameters)

	#-------------------------------------------------------------------------------

	def _compute_1B_energy(self, bead1):
		"""Evaluate the single-bead contribution in the configured energy unit."""

		return self.energy(bead1, **self.auxiliary_force_parameters)

	#-------------------------------------------------------------------------------

	def _compute_2B_energy(self, bead1, bead2, pointer):
		"""Evaluate one pair energy using the same geometry as the force callback."""

		return self.energy(bead1, bead2, pointer, **self.auxiliary_force_parameters)

	#-------------------------------------------------------------------------------

	def _compute_3B_energy(self, bead1, bead2, bead3, pointer12, pointer23):
		"""Evaluate one triplet energy using the two consecutive bond vectors."""

		return self.energy(bead1, bead2, bead3, pointer12, pointer23, **self.auxiliary_force_parameters)

	#-------------------------------------------------------------------------------

	def _compute_4B_energy(self, bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34):
		"""Return the energy assigned to one ordered quartet."""

		return self.energy(bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34, **self.auxiliary_force_parameters)

	#-------------------------------------------------------------------------------

	def __str__(self):

		string_template = 'Force: {}, energy: {}, auxiliary parameters: {}; {}-body {}'

		if self.bonded: bonded_string = 'bonded'
		else: bonded_string = 'nonbonded'

		return string_template.format(self.force.__name__, self.energy.__name__, self.auxiliary_force_parameters, self.how_many_body, bonded_string)

	#-------------------------------------------------------------------------------

	def __repr__(self):

		return self.__str__()

#-------------------------------------------------------------------------------

def set_interactions(input_data, beads):
	"""Construct the list of interaction evaluators for a simulation.

	:param dict input_data: Completed settings with Lennard-Jones and
	    custom-interaction switches and their required parameters.
	:param beads: All beads, including fixed participants and their connectivity.
	:returns: A list of :class:`Interactions` instances. The optional WCA, LJ,
	    LJ-Gauss or colloid term can be combined with :ref:`debye-huckel`.
	    Both precede bonds, angles, dihedrals and custom potentials.
	:raises ValueError: The nonbonded configuration is invalid.
	"""

	interactions_for_simulation = []

	gauss = lj_gauss_options(input_data)
	alpha = wca_prefactor(input_data)
	finite_lj = lj_cutoff_options(input_data)
	colloid = colloid_options(input_data)
	if gauss is not None:
		lj_alpha, model = gauss
		sites = _lj_sites(beads)
		if "cutoff" in model:
			_check_pair_range(beads, input_data.get("box_length"), model["cutoff"], sites, "LJ-Gauss")
		interactions_for_simulation.append(_LJGaussInteractions(lj_alpha, model))
	elif colloid is not None:
		sites = _colloid_sites(beads)
		if "cutoff" in colloid:
			_check_pair_range(beads, input_data.get("box_length"), colloid["cutoff"], sites, "colloid")
		interactions_for_simulation.append(_ColloidInteractions(colloid))
	elif alpha is not None:
		_lj_sites(beads)  # Reject invalid sites before the first step.
		interactions_for_simulation.append(_WCAInteractions(alpha))
	elif finite_lj is not None:
		six, twelve, alpha, cutoff = finite_lj
		_check_pair_range(beads, input_data.get("box_length"), cutoff, _lj_sites(beads), "LJ")
		interactions_for_simulation.append(_LJCutoffInteractions(six, twelve, alpha, cutoff))
	elif input_data.get("lennard_jones_6") or input_data.get("lennard_jones_12"):

		_set_lennard_jones_interactions(input_data, interactions_for_simulation)

	# Electrostatic forces add independently of the short-range model.
	dh = debye_huckel_options(input_data)
	if dh is not None:
		unit, model = dh
		charges = _charges(beads)
		if ("cutoff" in model and "box_length" in input_data
		        and model["cutoff"]["distance"] > input_data["box_length"]/2
		        and np.count_nonzero(charges) > 1
		        and any(b.mobile and b.charge != 0 for b in beads)):
			warnings.warn("Debye-Huckel cutoff exceeds half the box length. "
			              "Only the nearest periodic image contributes.", RuntimeWarning, stacklevel=2)
		interactions_for_simulation.append(_DebyeHuckelInteractions(unit, model))

	if "verlet_skin" in input_data:
		configure_verlet(interactions_for_simulation, input_data)

	if _are_bonds(beads):

		_set_harmonic_bond_interactions(input_data, interactions_for_simulation)

	if _are_angles(beads):

		_set_harmonic_angle_interactions(input_data, interactions_for_simulation)

	if any(bead.cosine_angles for bead in beads):
		interactions_for_simulation.append(_CosineAngleInteractions(input_data["box_length"]))

	if any(bead.dihedrals for bead in beads):
		interactions_for_simulation.append(_DihedralInteractions(input_data.get("box_length")))

	if input_data.get("custom_interactions"):

		_set_custom_interactions(input_data, interactions_for_simulation)

	return interactions_for_simulation

#-------------------------------------------------------------------------------

def _are_bonds(beads):
	"""Return whether any bead owns a bond record."""

	for bead in beads:

		if len(bead.bonded_with) > 0: return True

	return False

#-------------------------------------------------------------------------------

def _are_angles(beads):
	"""Return whether any bead owns an ordered angle record."""

	for bead in beads:

		if len(bead.angled_with) > 0: return True

	return False

#-------------------------------------------------------------------------------

def _set_harmonic_bond_interactions(input_data, interactions_for_simulation):
	"""Append the harmonic spring evaluator for the recorded bonds."""

	aux_keywords = [  ]

	aux = { keyword: input_data[keyword] for keyword in aux_keywords }

	i = Interactions(harmonic_bond_force, harmonic_bond_energy, auxiliary_force_parameters = aux, how_many_body = 2, bonded = True)

	interactions_for_simulation.append(i)

#-------------------------------------------------------------------------------

def _set_harmonic_angle_interactions(input_data, interactions_for_simulation):
	"""Append the three-bead harmonic angle evaluator with its box-length argument."""

	interactions_for_simulation.append(Interactions(
		harmonic_angle_force, harmonic_angle_energy, {"box_length": input_data["box_length"]},
		how_many_body=3, bonded=True))

#-------------------------------------------------------------------------------

def _lj_callbacks(six, twelve):
	"""Select the same pair callbacks with and without a cutoff."""
	if six and twelve:
		return LJ_6_12_force, LJ_6_12_energy
	if six:
		return LJ_6_attractive_force, LJ_6_attractive_energy
	return LJ_12_repulsive_force, LJ_12_repulsive_energy


def _set_lennard_jones_interactions(input_data, interactions_for_simulation):
	"""Preserve the original evaluation order for a simulation without a cutoff."""
	six, twelve = input_data["lennard_jones_6"], input_data["lennard_jones_12"]
	if six or twelve:
		force, energy = _lj_callbacks(six, twelve)
		aux = {"lennard_jones_alpha": input_data["lennard_jones_alpha"]}
		interactions_for_simulation.append(Interactions(force, energy, aux))

#-------------------------------------------------------------------------------

def _set_custom_interactions(input_data, interactions_for_simulation):
	"""Import a trusted user module and pair its force and energy callbacks by name.

	The penultimate name component supplies the body count. A separate
	``bonded`` component selects connectivity-based traversal.
	"""

	if not input_data["custom_interactions"]:

		return

	filename = input_data["custom_interactions_filename"]

	modulename = input_data["custom_interactions_filename"].split('/')[-1]

	filename_location = '/'.join( input_data["custom_interactions_filename"].split('/')[:-1] )

	sys.path.append(filename_location)

	aux = input_data["auxiliary_custom_interactions_keywords"]

	custom_module = importlib.import_module( modulename.split('.')[0] )

	energy_functions = [ function_name for function_name in dir(custom_module) if function_name[0] != "_" if function_name[-6:] == "energy" ]

	force_functions = [ function_name for function_name in dir(custom_module) if function_name[0] != "_" if function_name[-5:] == "force" ]

	energy_dictionary = { e[:-6]:e for e in energy_functions }

	force_dictionary = { f[:-5]:f for f in force_functions }

	assert len(energy_functions) == len(force_functions), """unequal number of energy and force 
															 functions in custom interactions file"""

	assert energy_dictionary.keys() == force_dictionary.keys(), """different names of force and
																  energy functions in custom 
																  interactions file"""

	for key in energy_dictionary.keys():

		if "bonded" in key.split('_'): bonded = True
		else: bonded = False

		how_many_body = int( key.split('_')[-2][:-1] )

		ff = eval( 'custom_module.' + force_dictionary[key] )

		ef = eval( 'custom_module.' + energy_dictionary[key] )

		interactions_for_simulation.append(Interactions(
			ff, ef, aux, bonded=bonded, how_many_body=how_many_body,
			box_length=input_data.get("box_length")))

	sys.path.pop()

#-------------------------------------------------------------------------------

def harmonic_bond_force(bead1, bead2, pointer):
	r"""Return :math:`k(r-r_0)\hat r_{12}` on bead 1 for a nonzero bond vector.

	:param bead1: Owner of the bond record ``[r0, k]``.
	:param bead2: Partner whose ID selects the record on ``bead1``.
	:param pointer: Displacement from the first to the second bead in Å.
	:returns: A three-component force towards the partner for a stretched bond.
	"""

	dist_eq, force_constant = bead1.bonded_how[bead2.bead_id]

	dist2 = _dist2_from_pointer(pointer)

	dist = math.sqrt(dist2)

	versor = pointer / dist

	return versor * force_constant * (dist - dist_eq)

#-------------------------------------------------------------------------------

def harmonic_bond_energy(bead1, bead2, pointer):
	"""Return :math:`k(r-r_0)^2/2` for one recorded bond.

	The distance is the norm of ``pointer``. The parameters are read from
	``bead1.bonded_how[bead2.bead_id]`` in Å and energy per Å².
	"""

	dist_eq, force_constant = bead1.bonded_how[bead2.bead_id]

	dist2 = _dist2_from_pointer(pointer)

	dist = math.sqrt(dist2)

	return 0.5 * force_constant * (dist - dist_eq)**2

#-------------------------------------------------------------------------------

def harmonic_angle_force(bead1, bead2, bead3, pointer12, pointer23, box_length):
	"""Compute the nine force components of a harmonic angle centered on bead 2.

	:param bead1: Owner of the angle record, keyed by the other two IDs.
	:param bead2: Vertex of the angle.
	:param bead3: Last bead in the ordered triplet.
	:param pointer12: Displacement from bead 1 to 2 in Å.
	:param pointer23: Displacement from bead 2 to 3 in Å.
	:param box_length: Kept for the callback interface. The supplied vectors
	    already incorporate the desired periodic images.
	:returns: Flat vector ordered as three components each for beads 1, 2 and 3.

	Use nonzero bond lengths and avoid collinear triplets. The expression
	contains the reciprocal sine of the bond angle.
	"""

	angle_eq, force_constant = bead1.angled_how[(bead2.bead_id, bead3.bead_id)]

	angle = angle_pbc(pointer12, pointer23)

	angle_eq *= np.pi / 180.0

	angle *= np.pi / 180.0

	dist2_12 = _dist2_from_pointer(pointer12)

	dist2_23 = _dist2_from_pointer(pointer23)

	dist_12 = math.sqrt(dist2_12)

	dist_23 = math.sqrt(dist2_23)

	scaffold = np.zeros(9)

	scaffold[:3] = ( pointer23 / dist_23 + np.cos(angle) * pointer12 / dist_12 ) / dist_12

	scaffold[3:6] = (pointer12 - pointer23) / dist_12 / dist_23 - np.cos(angle) * ( pointer12 / dist2_12 - pointer23 / dist2_23 )

	scaffold[6:] = -pointer12 / dist_12 / dist_23 - np.cos(angle) * pointer23 / dist2_23

	return force_constant * (angle - angle_eq) / np.sin(angle) * scaffold

#-------------------------------------------------------------------------------

def harmonic_angle_energy(bead1, bead2, bead3, pointer12, pointer23, box_length):
	r"""Return :math:`k(\theta-\theta_0)^2/2` for the angle at bead 2.

	Both consecutive vectors and the bead order follow :func:`harmonic_angle_force`.
	The equilibrium angle is stored in degrees. The difference is evaluated
	in radians with a force constant in energy per radian squared.
	"""

	angle_eq, force_constant = bead1.angled_how[(bead2.bead_id, bead3.bead_id)]

	angle = angle_pbc(pointer12, pointer23)

	angle_eq *= np.pi / 180.0

	angle *= np.pi / 180.0

	return 0.5 * force_constant * (angle - angle_eq)**2

#-------------------------------------------------------------------------------

def _cosine_angle_values(bead1, bead2, bead3, pointer12, pointer23):
	"""Compute the two unit vectors from the vertex, the energy and dU/dcos(theta)."""
	a = -np.asarray(pointer12, dtype=float)
	b = np.asarray(pointer23, dtype=float)
	ra = math.sqrt(a @ a)
	rb = math.sqrt(b @ b)
	if ra == 0.0 or rb == 0.0:
		raise ValueError("Undefined cosine angle: zero-length bond")
	u, v = a / ra, b / rb
	cosine = min(1.0, max(-1.0, float(u @ v)))
	energy = slope = 0.0
	for cos0, k in bead1.cosine_angles[(bead2.bead_id, bead3.bead_id)]:
		# For a linear target the small difference from ±1 can round to
		# zero. The squared chord gives the same difference without cancellation.
		if abs(cos0) == 1.0:
			chord = u - cos0 * v
			delta = -0.5 * cos0 * (chord @ chord)
		else:
			delta = cosine - cos0
		energy += 0.5 * k * delta**2
		slope += k * delta
	return energy, slope, cosine, u, v, ra, rb


def _cosine_angle_force_energy(bead1, bead2, bead3, pointer12, pointer23):
	"""Evaluate all terms on a triplet once and distribute their combined force."""
	energy, slope, c, u, v, ra, rb = _cosine_angle_values(
		bead1, bead2, bead3, pointer12, pointer23)
	# Differentiate the normalized dot product directly, including at 0 and pi.
	f1 = (-slope / ra) * (v - c * u)
	f3 = (-slope / rb) * (u - c * v)
	return np.concatenate((f1, -f1 - f3, f3)), energy


def cosine_angle_force(bead1, bead2, bead3, pointer12, pointer23, box_length=None):
	r"""Return the nine Cartesian forces of a cosine angle in bead order.

	The input vectors point from bead 1 to 2 and from bead 2 to 3. They
	already include periodic images, so the optional ``box_length`` is unused.
	For unit vectors :math:`u,v` pointing out from the vertex, the derivative
	of :math:`c=u\cdot v` with respect to the first position is
	:math:`(v-cu)/r_{12}`. This expression stays finite for collinear beads.

	:returns: Flat vector in the selected energy unit per Å.
	:raises ValueError: A bond has zero length.
	"""
	return _cosine_angle_force_energy(bead1, bead2, bead3, pointer12, pointer23)[0]


def cosine_angle_energy(bead1, bead2, bead3, pointer12, pointer23, box_length=None):
	r"""Sum :math:`K(\cos\theta-\cos\theta_0)^2/2` for one ordered triplet.

	Use :meth:`pyBrown.bead.Bead.add_cosine_angle` on the first bead. The
	second bead is the vertex. The coefficient has units of energy.
	See :func:`cosine_angle_force` for the vector convention.
	"""
	return _cosine_angle_values(bead1, bead2, bead3, pointer12, pointer23)[0]


class _CosineAngleInteractions(Interactions):
	"""Share the geometry between the force and energy during propagation."""

	def __init__(self, box_length):
		super().__init__(cosine_angle_force, cosine_angle_energy, bonded=True,
		                 how_many_body=3, box_length=box_length)

	_evaluate_3B = staticmethod(_cosine_angle_force_energy)


def _dihedral_potential(phi, terms):
	"""Sum the energy and its derivative with respect to the signed angle in radians."""
	energy = slope = 0.0
	for k, n, phase in terms:
		if n is None:
			# Shortest angular displacement. Use the -pi branch at the cusp.
			delta = math.remainder(phi - phase, 2 * math.pi)
			if delta == math.pi:
				delta = -math.pi
			energy += 0.5 * k * delta**2
			slope += k * delta
		else:
			arg = n * phi - phase
			energy += k * (1.0 + math.cos(arg))
			slope -= k * n * math.sin(arg)
	return energy, slope


def _dihedral_force_energy(bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34):
	"""Share the two plane normals and the derivative across every term of a quartet."""
	a, b, c = (np.asarray(r, dtype=float) for r in (pointer12, pointer23, pointer34))
	phi, n1, n2 = _dihedral_geometry(a, b, c)
	terms = bead1.dihedrals[(bead2.bead_id, bead3.bead_id, bead4.bead_id)]
	energy, slope = _dihedral_potential(phi, terms)

	# The endpoint gradients of phi are -|b| n1/|n1|² and +|b| n2/|n2|².
	# Project a and c onto the axis b to distribute the two inner forces.
	b2 = b @ b
	scale = slope * math.sqrt(b2)
	f1 = (scale / (n1 @ n1)) * n1
	f4 = (-scale / (n2 @ n2)) * n2
	transfer = ((a @ b) * f1 - (c @ b) * f4) / b2
	return np.concatenate((f1, -f1 - transfer, transfer - f4, f4)), energy


def dihedral_force(bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34):
	r"""Return all twelve Cartesian components of :math:`-\nabla U` in bead order.

	The input vectors are consecutive minimum-image displacements in Å.
	The first bead owns the ordered quartet. All its harmonic and periodic
	terms contribute to the derivative. The result uses the configured
	energy unit per Å. The accumulator discards forces on fixed beads.

	:raises ValueError: A zero bond or collinear triple makes the torsion undefined.

	See :ref:`dihedrals` and :func:`pyBrown.bead.dihedral_pbc`.
	"""
	return _dihedral_force_energy(bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34)[0]


def dihedral_energy(bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34):
	r"""Return the sum of all torsion energies on the ordered quartet.

	Use :meth:`pyBrown.bead.Bead.add_dihedral` to append terms. A harmonic term
	uses the shortest signed displacement from its equilibrium angle. A periodic
	term uses :math:`k[1+\cos(n\phi-\delta)]`. The bond vectors and sign
	convention are the same as for :func:`dihedral_force`.
	"""
	phi, _, _ = _dihedral_geometry(*(np.asarray(r, dtype=float)
	                                for r in (pointer12, pointer23, pointer34)))
	terms = bead1.dihedrals[(bead2.bead_id, bead3.bead_id, bead4.bead_id)]
	return _dihedral_potential(phi, terms)[0]


class _DihedralInteractions(Interactions):
	"""Evaluate the built-in energy and force in a single pass over each quartet."""

	def __init__(self, box_length):
		super().__init__(dihedral_force, dihedral_energy, bonded=True,
		                 how_many_body=4, box_length=box_length)

	_evaluate_4B = staticmethod(_dihedral_force_energy)

#-------------------------------------------------------------------------------

_WCA_RANGE = 2.0**(1.0 / 6.0)


def _lj_sites(beads):
	"""Read current LJ radii and well depths in the order of the pointer matrix."""
	values = np.array([(b.hard_core_radius, b.epsilon_LJ) for b in beads], dtype=float)
	if not np.isfinite(values).all() or (values < 0).any():
		raise ValueError("WCA, LJ-Gauss and cutoff LJ require finite nonnegative LJ radii and epsilon_LJ")
	return values.reshape(-1, 2).T


def _within_cutoff(dist2, sigma, eps1, eps2, radius):
	"""Test the strict pair cutoff before taking any reciprocal distances."""
	if not np.all(np.isfinite(dist2)):
		raise ValueError("Nonbonded interactions require finite pair distances")
	return (dist2 < radius * radius) & (sigma > 0) & (eps1 > 0) & (eps2 > 0)


def _wca_terms(dist2, sigma, epsilon, alpha):
	"""Return U'(r)/r and U for one or more pairs strictly inside the cutoff."""
	if np.any(dist2 == 0):
		raise ValueError("Undefined WCA force for coincident interacting beads")
	s2 = sigma * sigma / dist2
	s6 = s2 * s2 * s2
	# Completing the square avoids cancellation near the LJ minimum.
	# Clamp roundoff there so the last representable force cannot attract.
	delta = np.maximum(s6 - 0.5, 0.0)
	scale = alpha * epsilon * delta
	return -12.0 * scale * s6 / dist2, scale * delta


def _wca_pair(bead1, bead2, pointer, alpha):
	"""Apply the same cutoff and pair law as the batched simulation path."""
	alpha = wca_prefactor({"wca": True, "lennard_jones_alpha": alpha})
	(r1, r2), (e1, e2) = _lj_sites((bead1, bead2))
	sigma = r1 + r2
	dist2 = _dist2_from_pointer(pointer)
	if not _within_cutoff(dist2, sigma, e1, e2, _WCA_RANGE * sigma):
		return 0.0, 0.0
	return _wca_terms(dist2, sigma, math.sqrt(e1 * e2), alpha)


def WCA_energy(bead1, bead2, pointer, lennard_jones_alpha=4.0):
	r"""Return the Weeks–Chandler–Andersen pair energy in the input energy unit.

	For :math:`r < 2^{1/6}\sigma` the energy is
	:math:`\alpha\epsilon[(\sigma/r)^6 - 1/2]^2`. At and beyond this
	cutoff it is zero. The mixing rules are those of :func:`LJ_6_12_energy`.
	See :ref:`wca` for the distinction between LJ and hydrodynamic radii.

	:param bead1: First bead with its LJ radius and well depth.
	:param bead2: Second bead, using the same units.
	:param pointer: Minimum-image displacement from bead 1 to 2 in Å.
	:param float lennard_jones_alpha: Positive prefactor. At the default 4
	    the energy at :math:`r=\sigma` equals :math:`\epsilon`.
	:raises ValueError: Invalid parameters or coincident interacting beads.
	"""
	return _wca_pair(bead1, bead2, pointer, lennard_jones_alpha)[1]


def WCA_force(bead1, bead2, pointer, lennard_jones_alpha=4.0):
	r"""Return the WCA force on bead 1 in the input energy unit per Å.

	Arguments follow :func:`WCA_energy`. With :math:`s=(\sigma/r)^6`,
	the force below the cutoff is :math:`-12\alpha\epsilon s(s-1/2)
	\mathbf{r}_{12}/r^2`. It vanishes continuously at the cutoff.
	"""
	coefficient, _ = _wca_pair(bead1, bead2, pointer, lennard_jones_alpha)
	return coefficient * np.asarray(pointer, dtype=float)


def configure_verlet(interactions, data):
	"""Configure the search for finite-range pair terms on initialization and restart.

	The skin is an absolute distance in Å, independent of the cutoff units.
	The box manages its own hard-sphere list, even without pair forces.
	Each finite-range term has a separate list and physical cutoff.
	Untruncated interactions and HI retain their original geometry. See :ref:`verlet`.
	"""
	skin = verlet_skin(data)
	finite = [term for term in interactions if isinstance(term, _PairInteractions) and term.finite_range]
	if skin and not finite and not data.get("check_overlaps", False):
		raise ValueError("verlet_skin requires overlap checks or a finite-range pair interaction")
	if skin and "box_length" not in data:
		raise ValueError("verlet_skin requires box_length")
	for term in finite:
		term.verlet = VerletList(data["box_length"], skin) if skin else None


class _PairInteractions(Interactions):
	"""Share the dense and buffered traversal of nonbonded pair forces.

	Subclasses supply site data, pair eligibility and a joint energy and force kernel.
	Both searches pass active pairs in the same order to the same kernel.
	"""

	verlet = None  # Also applies to checkpoints written before this option.
	_rows = 128
	finite_range = True
	_sites = staticmethod(_lj_sites)

	def _compute_2B_nonbonded_force_and_energy(self, mobile_beads, immobile_beads,
	                                           pointers_mobile, pointers_mobile_immobile, F):
		forces = F.reshape(-1, 3)
		if self.verlet is not None:
			return self._accumulate_verlet(mobile_beads, immobile_beads, forces)
		mobile = self._sites(mobile_beads)
		energy = self._accumulate(pointers_mobile, forces, mobile)
		if len(immobile_beads):
			fixed = self._sites(immobile_beads)
			energy += self._accumulate(pointers_mobile_immobile, forces, mobile, fixed)
		return energy

	def _reach(self, sites):
		"""Per-site share of an additive cutoff, negative for inactive sites."""
		radii, eps = sites
		return np.where(eps > 0, 0.5 * self._radius(2.0 * radii), -1.0)

	def _active_pairs(self, dist2, first, second, i, j):
		"""Filter either a dense block or candidate pairs from the Verlet list."""
		sigma = first[0][i] + second[0][j]
		return _within_cutoff(dist2, sigma, first[1][i], second[1][j], self._radius(sigma))

	def _pair_terms(self, dist2, first, second, i, j):
		"""Mix LJ sites only for pairs that passed the distance test."""
		sigma = first[0][i] + second[0][j]
		epsilon = np.sqrt(first[1][i] * second[1][j])
		alpha = self.auxiliary_force_parameters["lennard_jones_alpha"]
		return self._terms(dist2, sigma, epsilon, alpha)

	def _apply_pairs(self, forces, i, j, p, dist2, first, second, fixed):
		"""Accumulate repeated row indices in the order of the dense reference."""
		coeff, u = self._pair_terms(dist2, first, second, i, j)
		force = coeff[:, None] * p
		np.add.at(forces, i, force)
		if not fixed:
			np.subtract.at(forces, j, force)
		return float(u.sum())

	def _accumulate_verlet(self, mobile, fixed, forces):
		"""Recheck the exact cutoff on current vectors, including on frozen HI steps."""
		beads = list(mobile) + list(fixed)
		sites = self._sites(beads)
		reach = self._reach(sites)
		blocks = self.verlet._current_blocks(_positions(beads), reach, len(mobile), self._rows)
		energy = [0.0, 0.0]
		for is_fixed, i, j, p in blocks:
			dist2 = np.einsum('ij,ij->i', p, p)
			active = self._active_pairs(dist2, sites, sites, i, j)
			if not active.any():
				continue
			i, j = i[active], j[active]
			energy[is_fixed] += self._apply_pairs(
				forces, i, j, p[active], dist2[active], sites, sites, is_fixed)
		return energy[0] + energy[1]

	def _accumulate(self, pointers, forces, mobile, fixed=None):
		"""Visit only j < i for mobile pairs and all columns for mobile–fixed pairs."""
		other = mobile if fixed is None else fixed
		energy = 0.0
		# Bound temporary storage to a strip of the existing displacement matrix.
		rows = self._rows
		for start in range(0, len(forces), rows):
			block = slice(start, start + rows)
			stop = start + rows if fixed is None else pointers.shape[1]
			p = pointers[block, :stop]
			dist2 = np.einsum('ijk,ijk->ij', p, p)
			active = self._active_pairs(dist2, mobile, other, (block, None), slice(None, stop))
			if fixed is None:
				# Local row i has global index start + i.
				active = np.tril(active, k=start - 1)
			i, j = np.nonzero(active)
			if not len(i):
				continue
			energy += self._apply_pairs(forces, start + i, j, p[i, j], dist2[i, j],
			                            mobile, other, fixed is not None)
		return energy


class _WCAInteractions(_PairInteractions):
	"""Keep the LJ minimum as the intrinsic WCA cutoff, including on restart."""

	def __init__(self, alpha):
		super().__init__(WCA_force, WCA_energy, {"lennard_jones_alpha": alpha})

	@staticmethod
	def _radius(sigma):
		return _WCA_RANGE * sigma

	_terms = staticmethod(_wca_terms)


def _lj_length(sigma, cutoff, key="distance"):
	"""Resolve a cutoff or switching distance in Å for the current pairs."""
	length = float(cutoff[key])
	return length * sigma if cutoff["unit"] == "sigma" else length


def _check_pair_range(beads, box_length, cutoff, sites, label):
	"""Check the cutoff for the largest pair with a mobile endpoint."""
	radii, eps = sites
	# Only pairs with a mobile endpoint can contribute. A site with zero
	# well depth must not set the largest required minimum-image distance.
	mobile = [i for i, b in enumerate(beads) if b.mobile and eps[i] > 0]
	if not mobile:
		return
	i = max(mobile, key=radii.__getitem__)
	partner = max((radii[j] for j in range(len(beads)) if j != i and eps[j] > 0), default=None)
	if partner is None:
		return
	sigma = radii[i] + partner
	if label == "colloid" and cutoff["distance"] <= sigma:
		raise ValueError("colloid cutoff must exceed the sum of material radii for every interacting pair")
	if box_length is not None and sigma > 0 and _lj_length(sigma, cutoff) > box_length / 2:
		warnings.warn(f"{label} cutoff exceeds half the box length for at least one pair. "
		              "Only the nearest periodic image contributes.", RuntimeWarning, stacklevel=3)


def _gaussian_profile(r, sigma, epsilon, gauss):
	"""Return the standardized displacement and Gaussian energy of each pair."""
	# Beyond 40 standard deviations exp(-z²/2) is zero in float64.
	# Bound z there so even an extremely narrow Gaussian has a finite
	# derivative in its tails (avoid multiplying zero by infinity).
	with np.errstate(over="ignore", under="ignore"):
		z = np.clip((r/sigma - gauss["center"]) / gauss["width"], -40., 40.)
		return z, (epsilon * gauss["height"]) * np.exp(-0.5*z*z)


def _lj_cutoff_terms(dist2, sigma, epsilon, alpha, six, twelve, cutoff, gauss=None):
	"""Return U'(r)/r and U for active pairs, sharing the reduced powers.

	The derivative is with respect to the physical distance in Å even
	when the input endpoints are dimensionless multiples of pair sigma.
	"""
	if alpha == 0:
		return np.zeros_like(dist2), np.zeros_like(dist2)
	if np.any(dist2 == 0):
		raise ValueError("Undefined LJ force for coincident interacting beads")
	s2 = sigma * sigma / dist2
	s6 = s2 * s2 * s2
	attraction = s6 if six else 0.0
	repulsion = s6 * s6 if twelve else 0.0
	scale = alpha * epsilon
	energy = scale * (repulsion - attraction)
	coeff = scale * (6.0 * attraction - 12.0 * repulsion) / dist2

	method = cutoff["method"] if cutoff is not None else None
	if method == "shift":
		rc = _lj_length(sigma, cutoff)
		c2 = sigma * sigma / (rc * rc)
		c6 = c2 * c2 * c2
		# Factor U(r) - U(rc) before multiplying by the energy scale.
		factor = (s6 + c6 if twelve else 0.0) - (1.0 if six else 0.0)
		energy = scale * (s6 - c6) * factor
	if method == "switch" or gauss is not None:
		r = np.sqrt(dist2)
	if gauss is not None and gauss["height"] > 0:
		# x = r/sigma, z = (x-center)/width. The Gaussian derivative
		# changes sign at its center, independently of the LJ slope.
		z, g = _gaussian_profile(r, sigma, epsilon, gauss)
		coeff -= (g*z / gauss["width"]) / (sigma*r)
		if method == "shift":
			_, offset = _gaussian_profile(rc, sigma, epsilon, gauss)
			g = g - offset
		energy += g
	if method == "switch":
		rc = _lj_length(sigma, cutoff)
		start = _lj_length(sigma, cutoff, "switch_from")
		# Apply the switch once, including its derivative on both terms.
		return _switch_terms(r, start, rc, coeff, energy)
	return coeff, energy


def _switch_terms(r, start, rc, coeff, energy):
	"""Apply the quintic potential switch and its product-rule derivative."""
	width = rc - start
	if np.any(width <= 0):
		raise ValueError("The switching endpoints coincide at this pair's precision")
	# Compute both endpoint distances directly. Factoring the quintic
	# in powers of (rc - r) preserves the small energy near the cutoff.
	x = np.clip((r - start) / width, 0.0, 1.0)
	y = np.clip((rc - r) / width, 0.0, 1.0)
	switch = y**3 * (1.0 + 3.0*x + 6.0*x*x)
	slope = -30.0 * x*x * y*y / width
	# The pointer points from bead 1 to 2, so F1 = (S U)' * pointer / r.
	coeff = switch * coeff + slope * energy / r
	energy = switch * energy
	return coeff, energy


# e²/(4π ε0) in J Å. Charges in the structure file are signed multiples of e.
_COULOMB_J_ANGSTROM = elementary_charge**2 * 1.e10 / (4.0*math.pi*epsilon_0)


def _dh_prefactor(unit, permittivity):
	"""Use the inverse of the box's force conversion for each output unit."""
	scale = _COULOMB_J_ANGSTROM / permittivity
	if unit == "kcal/mol":
		return joule_to_kcal_per_mole(scale)
	if unit == "eV":
		return joule_to_eV(scale)
	return scale


def _charges(beads):
	"""Read current signed valences, independently of LJ parameters."""
	q = np.asarray([b.charge for b in beads], dtype=float)
	if q.shape != (len(beads),) or not np.isfinite(q).all():
		raise ValueError("debye_huckel requires finite scalar bead charges")
	return q


def _charged_pairs(dist2, qi, qj, rc):
	"""Skip neutral endpoints before checking the origin or dividing by r."""
	if not np.all(np.isfinite(dist2)):
		raise ValueError("Debye-Huckel requires finite pair distances")
	return (qi != 0) & (qj != 0) & (dist2 < rc*rc)


def _dh_terms(dist2, charge_product, scale, model):
	"""Return U'(r)/r and U for each charged pair inside the cutoff."""
	if np.any(dist2 == 0):
		raise ValueError("Undefined Debye-Huckel force for coincident charged beads")
	r = np.sqrt(dist2)
	kappa = model["kappa"]
	# Beyond 750 screening lengths the exponential is zero in float64.
	# Keep its derivative finite even when kappa*r overflows.
	with np.errstate(over="ignore", under="ignore"):
		t = np.minimum(kappa*r, 750.)
		energy = scale * charge_product * np.exp(-t) / r
		coeff = -energy * (1.0+t) / dist2
	cutoff = model.get("cutoff")
	if cutoff is not None:
		rc = cutoff["distance"]
		if cutoff["method"] == "shift":
			# U(r) - U(rc) = U(r) [1 - (r/rc) exp(-kappa (rc-r))].
			# Keep the small difference accurate just below rc.
			gap = rc-r
			energy = energy * (gap - r*np.expm1(-kappa*gap)) / rc
		elif cutoff["method"] == "switch":
			return _switch_terms(r, cutoff["switch_from"], rc, coeff, energy)
	return coeff, energy


def _dh_pair(bead1, bead2, pointer, model, unit):
	"""Share parameter validation, charge selection and the batched kernel."""
	unit, model = debye_huckel_options({"debye_huckel": model, "energy_unit": unit})
	qi, qj = _charges((bead1, bead2))
	dist2 = _dist2_from_pointer(pointer)
	rc = model["cutoff"]["distance"] if "cutoff" in model else math.inf
	if not _charged_pairs(dist2, qi, qj, rc):
		return np.zeros(3), 0.
	scale = _dh_prefactor(unit, model["relative_permittivity"])
	coeff, energy = _dh_terms(dist2, qi*qj, scale, model)
	return coeff * np.asarray(pointer, dtype=float), float(energy)


def debye_huckel_energy(bead1, bead2, pointer, debye_huckel, energy_unit="joule"):
	"""Return the screened Coulomb energy of two point charges at the bead centers.

	:param bead1: First bead, with signed ``charge`` in elementary charge units.
	:param bead2: Second bead, with the same charge convention.
	:param pointer: Minimum-image vector from bead 1 to bead 2 in Å.
	:param dict debye_huckel: Inner :ref:`debye-huckel` settings, with
	    ``relative_permittivity``, one of ``debye_length`` or ``kappa``,
	    and an optional independent cutoff.
	:param str energy_unit: ``joule`` per molecule, ``kcal/mol`` or ``eV``.
	:returns: Signed pair energy, zero if either bead is neutral.
	:raises ValueError: Invalid parameters or coincident charged centers.
	"""
	return _dh_pair(bead1, bead2, pointer, debye_huckel, energy_unit)[1]


def debye_huckel_force(bead1, bead2, pointer, debye_huckel, energy_unit="joule"):
	"""Return the force on bead 1 in the specified energy unit per Å.

	Arguments follow :func:`debye_huckel_energy`. Opposite charges attract
	and like charges repel. A switch contributes its own derivative.
	"""
	return _dh_pair(bead1, bead2, pointer, debye_huckel, energy_unit)[0]


class _DebyeHuckelInteractions(_PairInteractions):
	"""Search charged sites only, even when they have zero LJ well depth."""

	_sites = staticmethod(_charges)

	def __init__(self, unit, model):
		super().__init__(debye_huckel_force, debye_huckel_energy,
		                 {"debye_huckel": model, "energy_unit": unit})
		self.scale = _dh_prefactor(unit, model["relative_permittivity"])
		self.finite_range = "cutoff" in model
		self.rc = model["cutoff"]["distance"] if self.finite_range else math.inf

	def _reach(self, charges):
		return np.where(charges != 0, 0.5*self.rc, -1.0)

	def _active_pairs(self, dist2, first, second, i, j):
		return _charged_pairs(dist2, first[i], second[j], self.rc)

	def _pair_terms(self, dist2, first, second, i, j):
		return _dh_terms(dist2, first[i]*second[j], self.scale,
		                 self.auxiliary_force_parameters["debye_huckel"])


def _colloid_sites(beads):
	"""Use the material radii. All sites participate, even for zero epsilon_LJ."""
	radii = np.asarray([b.hard_core_radius for b in beads], dtype=float)
	if not np.isfinite(radii).all() or np.any(radii <= 0):
		raise ValueError("colloid requires finite positive material radii (half the LJ diameters)")
	return radii, np.ones_like(radii)


def _colloid_terms(dist2, a, b, model):
	"""Apply one common cutoff to the sum of the active sphere integrals."""
	r = np.sqrt(dist2)
	coeff, energy = _sphere_terms(r, a, b, model)
	cutoff = model.get("cutoff")
	if cutoff is not None:
		rc = cutoff["distance"]
		if cutoff["method"] == "shift":
			_, offset = _sphere_terms(rc, a, b, model)
			energy = energy - offset
		elif cutoff["method"] == "switch":
			return _switch_terms(r, cutoff["switch_from"], rc, coeff, energy)
	return coeff, energy


def _colloid_pair(bead1, bead2, pointer, colloid):
	"""Use the batched kernel for a single pair, including its domain checks."""
	model = colloid_options({"colloid": colloid})
	radii, _ = _colloid_sites([bead1, bead2])
	dist2 = _dist2_from_pointer(pointer)
	rc = model["cutoff"]["distance"] if "cutoff" in model else math.inf
	if rc <= radii.sum():
		raise ValueError("colloid cutoff must exceed the sum of material radii")
	if not _within_cutoff(dist2, radii.sum(), 1., 1., rc):
		return np.zeros(3), 0.
	coeff, u = _colloid_terms(np.array([dist2]), radii[:1], radii[1:], model)
	return coeff[0] * np.asarray(pointer, dtype=float), float(u[0])


def colloid_energy(bead1, bead2, pointer, colloid):
	"""Return the selected volume-integrated LJ energy of two solid spheres.

	:param bead1: First bead. Its material radius is ``hard_core_radius`` in Å.
	:param bead2: Second bead, with an independent material radius.
	:param pointer: Minimum-image vector from bead 1 to bead 2 in Å.
	:param dict colloid: The :ref:`colloid` settings, including the Hamaker
	    constant in the simulation's energy unit. Repulsion requires the
	    microscopic LJ length ``sigma`` in Å.
	:raises ValueError: The model is invalid or the surface gap is nonpositive.

	The default combines exact Hamaker attraction with the leading small-gap
	repulsion. Set ``repulsion`` to ``"exact"`` for the full integral or
	``"none"`` for attraction alone. Neither term depends on ``epsilon_LJ``.
	"""
	return _colloid_pair(bead1, bead2, pointer, colloid)[1]


def colloid_force(bead1, bead2, pointer, colloid):
	"""Return the force on bead 1 in energy units per Å.

	Arguments follow :func:`colloid_energy`. The vector points along
	``pointer`` for attraction and opposite to it for repulsion. The
	derivative includes the potential switch when one is requested.
	"""
	return _colloid_pair(bead1, bead2, pointer, colloid)[0]


class _ColloidInteractions(_PairInteractions):
	"""Pass the two individual radii to the same kernel for both searches."""

	_sites = staticmethod(_colloid_sites)

	def __init__(self, model):
		super().__init__(colloid_force, colloid_energy, {"colloid": model})
		self.finite_range = "cutoff" in model

	def _radius(self, sigma):
		if self.finite_range:
			return self.auxiliary_force_parameters["colloid"]["cutoff"]["distance"]
		return math.inf

	def _pair_terms(self, dist2, first, second, i, j):
		return _colloid_terms(dist2, first[0][i], second[0][j],
		                      self.auxiliary_force_parameters["colloid"])


def _lj_cutoff_pair(bead1, bead2, pointer, alpha, six, twelve, cutoff, gauss=None):
	"""Apply the same simulation kernel for LJ and LJ-Gauss pair callbacks."""
	if gauss is None:
		validate_lj_cutoff(cutoff)
	if not math.isfinite(alpha):
		raise ValueError("lennard_jones_alpha must be finite")
	(r1, r2), (e1, e2) = _lj_sites((bead1, bead2))
	sigma = r1 + r2
	dist2 = _dist2_from_pointer(pointer)
	rc = _lj_length(sigma, cutoff) if cutoff is not None else math.inf
	if not _within_cutoff(dist2, sigma, e1, e2, rc):
		return np.zeros(3), 0.0
	coeff, u = _lj_cutoff_terms(dist2, sigma, math.sqrt(e1*e2), alpha, six, twelve, cutoff, gauss)
	return coeff * np.asarray(pointer, dtype=float), u


def _lj_gauss_pair(bead1, bead2, pointer, model, alpha):
	"""Normalize a standalone pair exactly as for a simulation."""
	alpha, gauss = lj_gauss_options({"lj_gauss": model, "lennard_jones_alpha": alpha})
	return _lj_cutoff_pair(bead1, bead2, pointer, alpha, True, True, gauss.get("cutoff"), gauss)


def LJ_gauss_energy(bead1, bead2, pointer, lj_gauss, lennard_jones_alpha=4.0):
	"""Return the LJ energy plus a positive Gaussian beyond the bare LJ minimum.

	:param bead1: First bead, with the LJ parameters of :func:`LJ_6_12_energy`.
	:param bead2: Second bead, with the same mixing rules.
	:param pointer: Minimum-image vector from bead 1 to bead 2 in Å.
	:param dict lj_gauss: The inner :ref:`lj-gauss` object. Height is in
	    units of the pair epsilon. Center and width are in pair diameters.
	    An optional cutoff acts on the sum of both terms.
	:param float lennard_jones_alpha: Prefactor of the LJ term alone.
	:returns: Energy in the selected energy unit. Zero well depth on either
	    bead disables the pair.
	"""
	return _lj_gauss_pair(bead1, bead2, pointer, lj_gauss, lennard_jones_alpha)[1]


def LJ_gauss_force(bead1, bead2, pointer, lj_gauss, lennard_jones_alpha=4.0):
	"""Return the force on bead 1 in energy units per Å.

	Arguments follow :func:`LJ_gauss_energy`. The force is the radial
	derivative times the unit vector from bead 1 to bead 2. A potential
	switch contributes its own derivative to the force.
	"""
	return _lj_gauss_pair(bead1, bead2, pointer, lj_gauss, lennard_jones_alpha)[0]


class _LJGaussInteractions(_PairInteractions):
	"""Keep the full LJ and Gaussian terms together for both pair searches."""

	def __init__(self, alpha, model):
		super().__init__(LJ_gauss_force, LJ_gauss_energy,
		                 {"lennard_jones_alpha": alpha, "lj_gauss": model})
		self.finite_range = "cutoff" in model

	def _radius(self, sigma):
		if self.finite_range:
			return _lj_length(sigma, self.auxiliary_force_parameters["lj_gauss"]["cutoff"])
		return math.inf

	def _terms(self, dist2, sigma, epsilon, alpha):
		model = self.auxiliary_force_parameters["lj_gauss"]
		return _lj_cutoff_terms(dist2, sigma, epsilon, alpha, True, True, model.get("cutoff"), model)


class _LJCutoffInteractions(_PairInteractions):
	"""Use the same selected LJ powers for the two callbacks and the block evaluator."""

	def __init__(self, six, twelve, alpha, cutoff):
		force, energy = _lj_callbacks(six, twelve)
		super().__init__(force, energy, {"lennard_jones_alpha": alpha,
		                               "lennard_jones_cutoff": cutoff})
		self.six, self.twelve = six, twelve

	def _radius(self, sigma):
		return _lj_length(sigma, self.auxiliary_force_parameters["lennard_jones_cutoff"])

	def _terms(self, dist2, sigma, epsilon, alpha):
		return _lj_cutoff_terms(dist2, sigma, epsilon, alpha, self.six, self.twelve,
		                        self.auxiliary_force_parameters["lennard_jones_cutoff"])

#-------------------------------------------------------------------------------

def LJ_6_attractive_force(bead1, bead2, pointer, lennard_jones_alpha, lennard_jones_cutoff=None):
	r"""Return the attractive force :math:`6\alpha\epsilon(\sigma/r)^6\hat r_{12}/r` on bead 1.

	The mixing rules and scale factor are given in :func:`LJ_6_12_energy`.
	Use ``lennard_jones_cutoff`` to apply :ref:`lj-cutoffs` to this term alone.
	"""

	if lennard_jones_cutoff is not None:
		return _lj_cutoff_pair(bead1, bead2, pointer, lennard_jones_alpha,
		                       True, False, lennard_jones_cutoff)[0]

	sigma = bead1.hard_core_radius + bead2.hard_core_radius

	epsilon = math.sqrt( bead1.epsilon_LJ * bead2.epsilon_LJ )

	dist2 = _dist2_from_pointer(pointer)

	dist = math.sqrt(dist2)

	s2 = sigma * sigma / dist2

	s6 = s2 * s2 * s2

	versor = pointer / dist

	return 6.0*lennard_jones_alpha*epsilon*s6/dist*versor

#-------------------------------------------------------------------------------

def LJ_6_attractive_energy(bead1, bead2, pointer, lennard_jones_alpha, lennard_jones_cutoff=None):
	r"""Return the attractive contribution :math:`-\alpha\epsilon(\sigma/r)^6` for one pair.

	The length of ``pointer`` supplies :math:`r`. See :func:`LJ_6_12_energy`
	for the mixing rules.
	Use ``lennard_jones_cutoff`` to apply :ref:`lj-cutoffs` to this term alone.
	"""

	if lennard_jones_cutoff is not None:
		return _lj_cutoff_pair(bead1, bead2, pointer, lennard_jones_alpha,
		                       True, False, lennard_jones_cutoff)[1]

	sigma = bead1.hard_core_radius + bead2.hard_core_radius

	epsilon = math.sqrt( bead1.epsilon_LJ * bead2.epsilon_LJ )

	dist2 = _dist2_from_pointer(pointer)

	s2 = sigma * sigma / dist2

	s6 = s2 * s2 * s2

	return -lennard_jones_alpha*epsilon*s6

#-------------------------------------------------------------------------------

def LJ_12_repulsive_force(bead1, bead2, pointer, lennard_jones_alpha, lennard_jones_cutoff=None):
	r"""Return the repulsive force :math:`-12\alpha\epsilon(\sigma/r)^{12}\hat r_{12}/r` on bead 1.

	The negative sign points away from bead 2. See :func:`LJ_6_12_energy`
	for the mixing rules.
	Use ``lennard_jones_cutoff`` to apply :ref:`lj-cutoffs` to this term alone.
	"""

	if lennard_jones_cutoff is not None:
		return _lj_cutoff_pair(bead1, bead2, pointer, lennard_jones_alpha,
		                       False, True, lennard_jones_cutoff)[0]

	sigma = bead1.hard_core_radius + bead2.hard_core_radius

	epsilon = math.sqrt( bead1.epsilon_LJ * bead2.epsilon_LJ )

	dist2 = _dist2_from_pointer(pointer)

	dist = math.sqrt(dist2)

	s2 = sigma * sigma / dist2

	s12 = s2 * s2 * s2 * s2 * s2 * s2

	versor = pointer / dist

	return -12.0*lennard_jones_alpha*epsilon*s12/dist*versor

#-------------------------------------------------------------------------------

def LJ_12_repulsive_energy(bead1, bead2, pointer, lennard_jones_alpha, lennard_jones_cutoff=None):
	r"""Return the repulsive contribution :math:`\alpha\epsilon(\sigma/r)^{12}` for one pair.

	The length of ``pointer`` supplies :math:`r`. See :func:`LJ_6_12_energy`
	for the mixing rules.
	Use ``lennard_jones_cutoff`` to apply :ref:`lj-cutoffs` to this term alone.
	"""

	if lennard_jones_cutoff is not None:
		return _lj_cutoff_pair(bead1, bead2, pointer, lennard_jones_alpha,
		                       False, True, lennard_jones_cutoff)[1]

	sigma = bead1.hard_core_radius + bead2.hard_core_radius

	epsilon = math.sqrt( bead1.epsilon_LJ * bead2.epsilon_LJ )

	dist2 = _dist2_from_pointer(pointer)

	s2 = sigma * sigma / dist2

	s12 = s2 * s2 * s2 * s2 * s2 * s2

	return lennard_jones_alpha*epsilon*s12

#-------------------------------------------------------------------------------

def LJ_6_12_energy(bead1, bead2, pointer, lennard_jones_alpha, lennard_jones_cutoff=None):
	r"""Evaluate both Lennard-Jones terms for a single pair.

	.. math::

	   U(r) = \alpha\epsilon\left[(\sigma/r)^{12}-(\sigma/r)^6\right].

	:param bead1: First bead with a Lennard-Jones radius and energy parameter.
	:param bead2: Second bead, using the same energy unit.
	:param pointer: Nonzero displacement from bead 1 to 2 in Å.
	:param float lennard_jones_alpha: Overall prefactor. The drivers default to 4.
	:param dict lennard_jones_cutoff: Optional :ref:`lj-cutoffs` specification.
	    Omit it to keep the full potential. The same keyword is available
	    on the single-power functions and all three force callbacks.
	:returns: Pair potential energy in the input energy unit.

	The length :math:`\sigma` is the sum of the two ``hard_core_radius``
	values. The pair energy scale is the geometric mean of the two
	``epsilon_LJ`` values. Hard-sphere checks use the hydrodynamic radii.
	"""

	if lennard_jones_cutoff is not None:
		return _lj_cutoff_pair(bead1, bead2, pointer, lennard_jones_alpha,
		                       True, True, lennard_jones_cutoff)[1]

	sigma = bead1.hard_core_radius + bead2.hard_core_radius

	epsilon = math.sqrt( bead1.epsilon_LJ * bead2.epsilon_LJ )

	dist2 = _dist2_from_pointer(pointer)

	s2 = sigma * sigma / dist2

	s6 = s2 * s2 * s2

	s12 = s6 * s6

	return lennard_jones_alpha*epsilon*(s12 - s6)

#-------------------------------------------------------------------------------

def LJ_6_12_force(bead1, bead2, pointer, lennard_jones_alpha, lennard_jones_cutoff=None):
	"""Return the full Lennard-Jones force on bead 1.

	Arguments and mixing rules follow :func:`LJ_6_12_energy`. The three
	components are in energy per Å, oriented along the supplied vector
	when attraction dominates and opposite to it when repulsion dominates.
	For :ref:`lj-cutoffs` with ``method="switch"``, the force includes the
	derivative of the switching function.
	"""

	if lennard_jones_cutoff is not None:
		return _lj_cutoff_pair(bead1, bead2, pointer, lennard_jones_alpha,
		                       True, True, lennard_jones_cutoff)[0]

	sigma = bead1.hard_core_radius + bead2.hard_core_radius

	epsilon = math.sqrt( bead1.epsilon_LJ * bead2.epsilon_LJ )

	dist2 = _dist2_from_pointer(pointer)

	dist = math.sqrt(dist2)

	s2 = sigma * sigma / dist2

	s6 = s2 * s2 * s2

	s12 = s6 * s6

	versor = pointer / dist

	return lennard_jones_alpha*epsilon/dist*(6*s6-12*s12)*versor

#-------------------------------------------------------------------------------

def kcal_per_mole_to_joule(value):
	r"""Convert kcal/mol to joules per molecule, using the code's factor :math:`6.9477\times10^{-21}`."""

	return 10**(-21) * 6.9477 * value

#-------------------------------------------------------------------------------

def joule_to_kcal_per_mole(value):
	"""Convert joules per molecule to kcal/mol for a scalar or NumPy array."""

	return value / ( 10**(-21) * 6.9477 )

#-------------------------------------------------------------------------------

def eV_to_joule(value):
	"""Convert eV to joules for a scalar or array, preserving any inverse-length factor."""

	return 10**(-19) * 1.602176634 * value

#-------------------------------------------------------------------------------

def joule_to_eV(value):
	"""Convert joules to eV for a scalar or array, preserving any inverse-length factor."""

	return value / ( 10**(-19) * 1.602176634 )

#-------------------------------------------------------------------------------

def _dist2_from_pointer(pointer):
	"""Return the squared Euclidean length of a Cartesian displacement."""

	return pointer[0]*pointer[0] + pointer[1]*pointer[1] + pointer[2]*pointer[2]

#-------------------------------------------------------------------------------
