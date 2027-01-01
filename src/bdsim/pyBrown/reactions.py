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

"""Evaluate reaction rules on the geometry at the start of a simulation step.

A rule has four fields separated by vertical bars. For example, stop a
trajectory when a bead labeled A comes within 4 Å of a bead labeled B.

>>> from pyBrown.bead import Bead, compute_pointer_pbc_matrix
>>> from pyBrown.reactions import set_reactions
>>> config = {"reaction_configuration_strings": ["capture | A+B->C | dist A B < 4 | end_simulation"]}
>>> rule, = set_reactions(config)
>>> beads = [Bead([0., 0., 0.], 1., "A", bead_id=1), Bead([3., 0., 0.], 1., "B", bead_id=2)]
>>> rule.check_for_reactions(beads, compute_pointer_pbc_matrix(beads, 30.))
>>> rule.reaction_count, rule.end_simulation
(1, True)

The substrate labels select candidate groups. The effect specifies what
changes. Product labels are stored as metadata. This example leaves both
beads present and signals the driver to stop.
"""

import math
import numpy as np

from itertools import product

#-------------------------------------------------------------------------------

class Reactions():
	"""Parse one irreversible reaction and retain its counts, flags and optional random stream.

	:param str reaction_name: Identifier used in pathway counts.
	:param str reaction_string: Label expression such as ``A+B->C``. Use
	    ``+`` to separate labels and omit spaces around the arrow and plus
	    signs. Repeated labels specify multiplicity.
	:param str condition_string: Comma-separated tests evaluated in order.
	    Use single spaces between the tokens within each condition.
	:param str effect_string: Action such as ``end_simulation``, ``freeze``
	    or ``unfreeze``. See the limitation on ``bond`` below.

	.. rubric:: Conditions

	* ``dist A B < 4`` compares the center distance in Å. The label order
	  is interchangeable. For two fixed beads, a stored bond takes the
	  place of a distance check.
	* ``pole_dist A B C <= 2`` compares the distance to C from the pole on
	  B facing away from A. Both consecutive displacements must be available.
	* ``random 0.1`` passes with probability 0.1 on each evaluation reached.
	  Place the random test last to draw only for geometrically eligible groups.

	Distance comparisons support ``<``, ``<=``, ``>`` and ``>=``. All conditions
	must hold for a group to trigger. A probability is per evaluation and
	depends on how often the rule is checked.

	.. warning::

	   The current ``bond`` effect uses positions within the candidate tuple
	   as indices into the combined bead list. It can select the wrong beads
	   when a reactive group is a subset of a larger system. Verify bond
	   identities before relying on that effect.
	"""

	def __init__(self, reaction_name, reaction_string, condition_string, effect_string):

		self.reaction_name = reaction_name.strip()

		self._parse_reaction_string(reaction_string.strip())

		self._parse_condition_string(condition_string.strip())

		self._parse_effect_string(effect_string.strip())

		self.reaction_count = 0

		self.end_simulation = False

		self.refresh_box = False

	#-------------------------------------------------------------------------------

	def check_for_reactions(self, mobile_beads, pointers_mobile, immobile_beads = [], pointers_mobile_immobile = []):
		"""Test all distinct candidate groups and apply the effect to each match.

		:param mobile_beads: Ordered list of the ``M`` mobile beads.
		:param pointers_mobile: Mobile-pair displacement array of shape ``(M, M, 3)``.
		:param immobile_beads: Ordered list of the ``K`` fixed beads.
		:param pointers_mobile_immobile: Mobile-to-fixed displacements of shape
		    ``(M, K, 3)`` when fixed beads participate.
		:returns: ``None``. Read ``reaction_count``, ``end_simulation`` and
		    ``refresh_box`` on the rule after evaluation.

		Indices refer to the mobile list followed by the fixed list. Conditions
		use the supplied geometry. A successful effect may change bead mobility
		or connectivity in place. The integrator uses ``refresh_box`` to decide
		when to rebuild the corresponding state.
		"""

		self.refresh_box = False

		beads = mobile_beads + immobile_beads

		bead_indices = [ i for i in range(len(beads)) ]

		unique_ntuples = [ ntuple for ntuple in self._unique_ntuples(bead_indices)
						   if self._ntuple_is_reactive(ntuple, beads) ]

		for ntuple in unique_ntuples:

			if self._reaction_criterion(ntuple, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile): self._reaction_effect(ntuple, beads)

	#-------------------------------------------------------------------------------

	def _initialize_pseudorandom_number_generation(self, seed):
		"""Create a separate stream for probabilistic conditions and reset its draw counter."""

		if seed is None:
			self.seed = np.random.randint(2**32 - 1)
		else:
			self.seed = seed
		self.pseudorandom_number_generator = np.random.RandomState(self.seed)
		self.draw_count = 0

	#-------------------------------------------------------------------------------

	def _parse_reaction_string(self, reaction_string):
		"""Split a forward reaction and count the required occurrences of each substrate label."""

		self.reaction_string = reaction_string

		assert '->' in reaction_string, 'Invalid reaction string: no "->" symbol in reaction string'

		if '<->' in reaction_string:

			# not used yet

			lhs, rhs = reaction_string.split('<->')

			print('not implemented yet')

			1/0

		elif '->' in reaction_string:

			lhs, rhs = reaction_string.split('->')

		self.substrates = lhs.split('+')

		self.products = rhs.split('+')

		self.number_of_substrates = len(self.substrates)

		self.substrates_count = { name:0 for name in self.substrates }

		for name in self.substrates:

			self.substrates_count[name] += 1

	#-------------------------------------------------------------------------------

	def _parse_condition_string(self, condition_string):
		"""Parse the comma-separated distance, pole-distance and probability tests in input order."""

		self.conditions = []

		self.condition_types = []

		for single_condition in condition_string.split(','):

			if single_condition.strip().split(' ')[0] == 'dist':

				self._parse_dist_condition(single_condition)

			elif single_condition.strip().split(' ')[0] == 'pole_dist':

				self._parse_pole_dist_condition(single_condition)

			elif single_condition.strip().split(' ')[0] == 'random':

				self._parse_random_condition(single_condition)

			else:

				print('unknown reaction condition')

				1/0

	#-------------------------------------------------------------------------------

	def _parse_dist_condition(self, single_condition):
		"""Store the distance operator and threshold under both orders of the two labels."""

		dist_condition_dictionary = {}

		_, label1, label2, sign, string_dist = single_condition.strip().split(' ')

		dist = float(string_dist)

		dist_condition_dictionary[label1+" "+label2] = (sign, dist)

		dist_condition_dictionary[label2+" "+label1] = (sign, dist)

		self.conditions.append(dist_condition_dictionary)

		self.condition_types.append("dist")

	#-------------------------------------------------------------------------------

	def _parse_pole_dist_condition(self, single_condition):
		"""Keep the order of the three labels because the first pair defines the pole direction."""

		pole_dist_condition_dictionary = {}

		_, label1, label2, label3, sign, string_dist = single_condition.strip().split(' ')

		dist = float(string_dist)

		pole_dist_condition_dictionary[label1+" "+label2+" "+label3] = (sign, dist)

		self.conditions.append(pole_dist_condition_dictionary)

		self.condition_types.append("pole_dist")

	#-------------------------------------------------------------------------------

	def _parse_angle_condition(self, single_condition):
		"""Store an angle condition. The main condition parser currently leaves this helper unused."""

		angle_condition_dictionary = {}

		_, label1, label2, label3, sign, string_angle = single_condition.strip().split(' ')

		angle = float(string_angle)

		angle_condition_dictionary[label1+" "+label2+" "+label3] = (sign, angle)

		# permutations???

		self.conditions.append(angle_condition_dictionary)

		self.condition_types.append("angle")

	#-------------------------------------------------------------------------------

	def _parse_random_condition(self, single_condition):
		"""Parse a probability and prepare the reaction-specific random stream."""

		if len( single_condition.strip().split(' ') ) == 3:

			_, probability, seed = single_condition.strip().split(' ')

		elif len( single_condition.strip().split(' ') ) == 2:

			_, probability = single_condition.strip().split(' ')

			probability = float(probability)

			seed = None

		else:

			print('error in parsing condition string')

			1/0

		self._initialize_pseudorandom_number_generation(seed)

		self.conditions.append(probability)

		self.condition_types.append("random")

	#-------------------------------------------------------------------------------

	def _parse_effect_string(self, effect_string):
		"""Store the action text for dispatch after a successful condition check."""

		self.effect_string = effect_string

	#-------------------------------------------------------------------------------

	def _reaction_criterion(self, ntuple, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile):
		"""Evaluate the conjunction in order, skipping later draws after a failed condition."""

		answer = True

		for i in range(len(self.conditions)):

			condition = self.conditions[i]

			condition_type = self.condition_types[i]

			if condition_type == "dist": answer = answer and self._reaction_criterion_dist(ntuple, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, condition)

			elif condition_type == "pole_dist": answer = answer and self._reaction_criterion_pole_dist(ntuple, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, condition)

			elif condition_type == "angle": answer = answer and self._reaction_criterion_angle(ntuple, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, condition)

			elif condition_type == "random": answer = answer and self._reaction_criterion_random(condition)

			else: 1/0

		return answer

	#-------------------------------------------------------------------------------

	def _reaction_criterion_dist(self, ntuple, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, condition):
		"""Check every matching label pair in a group against its distance threshold."""

		beads = mobile_beads + immobile_beads

		for i in range(1, len(ntuple)):

			index_i = ntuple[i]

			bead_i = beads[ntuple[i]]

			for j in range(i):

				index_j = ntuple[j]

				bead_j = beads[ntuple[j]]

				if bead_i.label+" "+bead_j.label not in condition.keys():

					continue

				pointer = _return_proper_pointer(index_i, index_j, pointers_mobile, pointers_mobile_immobile)

				if pointer is not None:

					dist2 = pointer[0]*pointer[0] + pointer[1]*pointer[1] + pointer[2]*pointer[2]

					dist = math.sqrt(dist2)

					# print('dist={}\n'.format(dist))

					sign, dist_value = condition[bead_i.label+" "+bead_j.label]

					if sign == ">":

						if dist <= dist_value:

							return False

					if sign == ">=":

						if dist < dist_value:

							return False

					if sign == "<=":

						if dist > dist_value:

							return False

					if sign == "<":

						if dist >= dist_value:

							return False

				else:

					if bead_j.bead_id in bead_i.bonded_with or bead_i.bead_id in bead_j.bonded_with:

						continue

					else:

						return False

		return True

	#-------------------------------------------------------------------------------

	def _reaction_criterion_pole_dist(self, ntuple, mobile_beads, immobile_beads, pointers_mobile, pointers_mobile_immobile, condition):
		"""Check ordered triples using the two supplied periodic displacements and the middle radius."""

		beads = mobile_beads + immobile_beads

		for i in range(len(ntuple)):

			index_i = ntuple[i]

			bead_i = beads[ntuple[i]]

			for j in range(len(ntuple)):

				if j == i: continue

				index_j = ntuple[j]

				bead_j = beads[ntuple[j]]

				for k in range(len(ntuple)):

					if k == i or k == j: continue

					index_k = ntuple[k]

					bead_k = beads[ntuple[k]]

					if bead_i.label+" "+bead_j.label+" "+bead_k.label not in condition.keys():

						continue

					pointer1 = _return_proper_pointer(index_i, index_j, pointers_mobile, pointers_mobile_immobile)

					pointer2 = _return_proper_pointer(index_j, index_k, pointers_mobile, pointers_mobile_immobile)

					if pointer1 is not None and pointer2 is not None:

						p_pointer = pointer2 - pointer1 * bead_j.a / np.linalg.norm(pointer1)

						p_dist = np.sqrt( p_pointer[0]*p_pointer[0] + p_pointer[1]*p_pointer[1] + p_pointer[2]*p_pointer[2] )

						sign, dist_value = condition[bead_i.label+" "+bead_j.label+" "+bead_k.label]

						if sign == ">":

							if p_dist <= dist_value:

								return False

						if sign == ">=":

							if p_dist < dist_value:

								return False

						if sign == "<=":

							if p_dist > dist_value:

								return False

						if sign == "<":

							if p_dist >= dist_value:

								return False

					else:

						1/0

		return True

	#-------------------------------------------------------------------------------

	def _reaction_criterion_random(self, probability):
		"""Count one uniform draw and compare it with the probability for this evaluation."""

		a = self.pseudorandom_number_generator.uniform(0.0, 1.0)

		self.draw_count += 1

		return ( a < probability )

	#-------------------------------------------------------------------------------

	def _reaction_effect(self, ntuple, beads):
		"""Count a matched group and dispatch its stopping, mobility or bonding action."""

		self.reaction_count += 1

		if self.effect_string == "end_simulation":

			self.end_simulation = True

		elif self.effect_string == "freeze":

			self._reaction_effect_freeze(ntuple, beads)

		elif self.effect_string == "unfreeze":

			self._reaction_effect_unfreeze(ntuple, beads)

		elif "bond" in self.effect_string:

			self._reaction_effect_bond(ntuple, beads)

		else:

			print('unknown reaction effect')

			1/0

	#-------------------------------------------------------------------------------

	def _reaction_effect_freeze(self, ntuple, beads):
		"""Immobilize the group and mark previously unconnected pairs with zero-strength bonds."""

		change_in_mobility = False

		for i in ntuple:

			change_in_mobility = change_in_mobility or beads[i].mobile

			beads[i].mobile = False

		if change_in_mobility:

			for i in ntuple:

				for j in ntuple:

					if i == j: continue

					if beads[j].bead_id in beads[i].bonded_with or beads[i].bead_id in beads[j].bonded_with:

						continue

					else:

						beads[i].bonded_with.append(beads[j].bead_id)

						beads[i].bonded_how[beads[j].bead_id] = (0.0, 0.0)

			self.refresh_box = True

		else:

			self.refresh_box = False

	#-------------------------------------------------------------------------------

	def _reaction_effect_unfreeze(self, ntuple, beads):
		"""Restore mobility and remove the zero-strength marker bonds created by freezing."""

		change_in_mobility = False

		for i in ntuple:

			change_in_mobility = change_in_mobility or not beads[i].mobile

			beads[i].mobile = True

		if change_in_mobility:

			for i in ntuple:

				for j in ntuple:

					if i == j: continue

					if beads[j].bead_id in beads[i].bonded_with:

						if beads[i].bonded_how[beads[j].bead_id] == (0.0, 0.0):

							beads[i].bonded_with.remove(beads[j].bead_id)

							del beads[i].bonded_how[beads[j].bead_id]

					elif beads[i].bead_id in beads[j].bonded_with:

						if beads[j].bonded_how[beads[i].bead_id] == (0.0, 0.0):

							beads[j].bonded_with.remove(beads[i].bead_id)

							del beads[j].bonded_how[beads[i].bead_id]

					else:

						print('surprise')

						1/0

			self.refresh_box = True

		else:

			self.refresh_box = False

	#-------------------------------------------------------------------------------

	def _reaction_effect_bond(self, ntuple, beads):
		"""Read equilibrium distance and spring constant and add missing pair records.

		The current loop indexes ``beads`` by local offsets. For a general
		subset those offsets can differ from ``ntuple[i]`` and ``ntuple[j]``.
		"""

		change_in_bonds = False

		string_segments = self.effect_string.split()
		dist_eq = float( string_segments[1] )
		force_constant = float( string_segments[3] )

		for i in range(1, len(ntuple)):

			for j in range(i):

				b1 = beads[i]

				b2 = beads[j]

				if b2.bead_id in b1.bonded_with or b1.bead_id in b2.bonded_with:

					continue

				else:

					change_in_bonds = change_in_bonds or True

				b1.bonded_with.append(b2.bead_id)

				b1.bonded_how[b2.bead_id] = [dist_eq, force_constant]

		if change_in_bonds:
			self.refresh_box = True
		else:
			self.refresh_box = False

	#-------------------------------------------------------------------------------

	def _unique_ntuples(self, indices):
		"""Enumerate unordered groups of distinct indices with the required substrate count."""

		ntuples = list( product(indices, repeat = self.number_of_substrates) )

		unique_ntuples = set( [ frozenset(ntuple) for ntuple in ntuples if len(frozenset(ntuple)) == self.number_of_substrates ] )

		return list( list(ntuple) for ntuple in unique_ntuples )

	#-------------------------------------------------------------------------------

	def _ntuple_is_reactive(self, ntuple, beads):
		"""Match substrate labels and multiplicities independently of bead order."""

		if len(ntuple) != self.number_of_substrates: return False

		if len(set(ntuple)) < len(ntuple): return False

		from_ntuple = { name:0 for name in self.substrates }

		for index in ntuple:

			label = beads[index].label

			if label in from_ntuple.keys(): from_ntuple[ label ] += 1

		return self.substrates_count == from_ntuple

	#-------------------------------------------------------------------------------

	def __str__(self):

		string_template = 'Reaction: {}'

		return string_template.format(self.reaction_name + ' ' + self.reaction_string)

	#-------------------------------------------------------------------------------

	def __repr__(self):

		return self.__str__()

#-------------------------------------------------------------------------------

def set_reactions(input_data):
	"""Build one :class:`Reactions` object per configured rule, in input order.

	:param dict input_data: Settings with an optional ``reaction_configuration_strings``
	    list. Each entry has the form ``name | substrates->products | tests | effect``.
	:returns: A list of parsed rules, empty when the setting is absent.
	:raises AssertionError: A rule has the wrong number of fields or lacks a forward arrow.
	"""

	reactions_for_simulation = []

	if "reaction_configuration_strings" in input_data.keys():

		for reaction_configuration_string in input_data["reaction_configuration_strings"]:

			assert len( reaction_configuration_string.split('|') ) == 4, 'incorrect reaction configuration string'

			reaction_name, reaction_string, condition_string, effect_string = reaction_configuration_string.split('|')

			reactions_for_simulation.append( Reactions(reaction_name, reaction_string, condition_string, effect_string) )

	return reactions_for_simulation

#-------------------------------------------------------------------------------

def _return_proper_pointer(i, j, pointers_mobile, pointers_mobile_immobile):
	"""Look up the vector from row i to row j in mobile-first ordering.

	Reverse the sign when the first bead is fixed. Two fixed beads have
	no stored displacement, in which case the result is ``None``.
	"""

	limitter = len(pointers_mobile)

	if i < limitter and j < limitter:

		return pointers_mobile[i][j]

	elif i < limitter and j >= limitter:

		j -= limitter

		return pointers_mobile_immobile[i][j]

	elif i >= limitter and j < limitter:

		i -= limitter

		return -pointers_mobile_immobile[j][i]

	else:

		return None

#-------------------------------------------------------------------------------