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

"""Define planar walls for the translation tests in :mod:`pyBrown.bead`.

A plane uses a point and a normal in the same coordinate system as the
unwrapped move. Sphere–sphere reflections use a separate contact model.
"""

import numpy as np

class Plane():
	"""Represent an oriented plane by a reference point and a normal vector.

	:param plane_point: Three coordinates of any point on the plane in Å.
	:param normal_vector: Three components of a unit normal. The constructor
	    stores the supplied components directly. Their length affects the
	    surface offset used by the bead crossing test.
	:param str label: Descriptive name for printed output.

	Two planes compare equal when their normals match component by component
	and their points differ by a vector perpendicular to that normal.
	The comparison uses exact equality and ignores labels.

	>>> from pyBrown.plane import Plane
	>>> wall = Plane([6., 0., 0.], [1., 0., 0.])
	>>> wall.keep_in_box(10.)
	>>> wall.plane_point.tolist()
	[-4.0, 0.0, 0.0]
	"""

	def __init__(self, plane_point, normal_vector, label = "XXX"):

		self.plane_point = np.array(plane_point)
		self.normal_vector = np.array(normal_vector)
		self.label = label

	#-------------------------------------------------------------------------------

	def keep_in_box(self, box_length):
		"""Translate the reference point into the primary periodic cell in place.

		:param float box_length: Positive edge :math:`L` in Å. Each coordinate
		    is wrapped into :math:`[-L/2,L/2)`. The normal stays unchanged.
		"""
		for i in range(3):
			while self.plane_point[i] < -box_length / 2:
				self.plane_point[i] += box_length
			while self.plane_point[i] >= box_length / 2:
				self.plane_point[i] -= box_length

	#-------------------------------------------------------------------------------

	def __str__(self):

		return "{}: plane_point = {}, normal_vector = {}".format(self.label, self.plane_point, self.normal_vector)

	#-------------------------------------------------------------------------------

	def __repr__(self):

		return self.__str__()

	#-------------------------------------------------------------------------------

	def __eq__(self, p):

		if isinstance( p, Plane ):
			return ( np.all( self.normal_vector == p.normal_vector ) ) and ( np.dot(p.plane_point - self.plane_point, self.normal_vector) == 0.0 )
		return False
