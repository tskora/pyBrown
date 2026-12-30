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

import numpy as np
import os.path
import sys
sys.path.insert(0, os.path.abspath( os.path.join(os.path.dirname(__file__), '..') ))
import unittest

from pyBrown.bead import Bead, compute_pointer_pbc_matrix
from pyBrown.diffusion import RPY_Smith_M_matrix, JO_R_lubrication_correction_matrix

#-------------------------------------------------------------------------------

class TestDiffusion(unittest.TestCase):

	def test_R_lub_corr_symmetry_cichocki(self):

		box_length = 30.0

		lubrication_cutoff = 10.0
		cichocki_correction = True

		beads_1 = [ Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0) ]
		pointers_1 = compute_pointer_pbc_matrix(beads_1, box_length)

		beads_2 = [ Bead([4.0, 0.0, 0.0], 2.0), Bead([0.0, 0.0, 0.0], 1.0) ]
		pointers_2 = compute_pointer_pbc_matrix(beads_2, box_length)

		R_1 = JO_R_lubrication_correction_matrix(beads_1, pointers_1, lubrication_cutoff, cichocki_correction)
		R_2 = JO_R_lubrication_correction_matrix(beads_2, pointers_2, lubrication_cutoff, cichocki_correction)

		N = 3*len(beads_1)

		for i in range(N):
			for j in range(N):
				self.assertAlmostEqual(R_1[i][j], R_2[(i+3)%N][(j+3)%N], places = 7)

		beads_1 = [ Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0), Bead([10.0, 0.0, 0.0], 3.0) ]
		pointers_1 = compute_pointer_pbc_matrix(beads_1, box_length)

		beads_2 = [ Bead([10.0, 0.0, 0.0], 3.0), Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0) ]
		pointers_2 = compute_pointer_pbc_matrix(beads_2, box_length)

		R_1 = JO_R_lubrication_correction_matrix(beads_1, pointers_1, lubrication_cutoff, cichocki_correction)
		R_2 = JO_R_lubrication_correction_matrix(beads_2, pointers_2, lubrication_cutoff, cichocki_correction)

		N = 3*len(beads_1)

		for i in range(N):
			for j in range(N):
				self.assertAlmostEqual(R_1[i][j], R_2[(i+3)%N][(j+3)%N], places = 7)

	#-------------------------------------------------------------------------------

	def test_R_lub_corr_symmetry_no_cichocki(self):

		box_length = 30.0

		lubrication_cutoff = 10.0
		cichocki_correction = False

		beads_1 = [ Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0) ]
		pointers_1 = compute_pointer_pbc_matrix(beads_1, box_length)

		beads_2 = [ Bead([4.0, 0.0, 0.0], 2.0), Bead([0.0, 0.0, 0.0], 1.0) ]
		pointers_2 = compute_pointer_pbc_matrix(beads_2, box_length)

		R_1 = JO_R_lubrication_correction_matrix(beads_1, pointers_1, lubrication_cutoff, cichocki_correction)
		R_2 = JO_R_lubrication_correction_matrix(beads_2, pointers_2, lubrication_cutoff, cichocki_correction)

		N = 3*len(beads_1)

		for i in range(N):
			for j in range(N):
				self.assertAlmostEqual(R_1[i][j], R_2[(i+3)%N][(j+3)%N], places = 7)

		beads_1 = [ Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0), Bead([10.0, 0.0, 0.0], 3.0) ]
		pointers_1 = compute_pointer_pbc_matrix(beads_1, box_length)

		beads_2 = [ Bead([10.0, 0.0, 0.0], 3.0), Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0) ]
		pointers_2 = compute_pointer_pbc_matrix(beads_2, box_length)

		R_1 = JO_R_lubrication_correction_matrix(beads_1, pointers_1, lubrication_cutoff, cichocki_correction)
		R_2 = JO_R_lubrication_correction_matrix(beads_2, pointers_2, lubrication_cutoff, cichocki_correction)

		N = 3*len(beads_1)

		for i in range(N):
			for j in range(N):
				self.assertAlmostEqual(R_1[i][j], R_2[(i+3)%N][(j+3)%N], places = 7)

	#-------------------------------------------------------------------------------

	def test_M_RPY_Smith_symmetry(self):

		box_length = 30.0
		alpha = np.sqrt(np.pi)
		m = 2
		n = 2

		beads_1 = [ Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0) ]
		pointers_1 = compute_pointer_pbc_matrix(beads_1, box_length)

		beads_2 = [ Bead([4.0, 0.0, 0.0], 2.0), Bead([0.0, 0.0, 0.0], 1.0) ]
		pointers_2 = compute_pointer_pbc_matrix(beads_2, box_length)

		M_1 = RPY_Smith_M_matrix(beads_1, pointers_1, box_length, alpha, m, n)
		M_2 = RPY_Smith_M_matrix(beads_2, pointers_2, box_length, alpha, m, n)

		N = 3*len(beads_1)

		for i in range(N):
			for j in range(N):
				self.assertAlmostEqual(M_1[i][j], M_2[(i+3)%N][(j+3)%N], places = 7)

		beads_1 = [ Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0), Bead([10.0, 0.0, 0.0], 3.0) ]
		pointers_1 = compute_pointer_pbc_matrix(beads_1, box_length)

		beads_2 = [ Bead([10.0, 0.0, 0.0], 3.0), Bead([0.0, 0.0, 0.0], 1.0), Bead([4.0, 0.0, 0.0], 2.0) ]
		pointers_2 = compute_pointer_pbc_matrix(beads_2, box_length)

		M_1 = RPY_Smith_M_matrix(beads_1, pointers_1, box_length, alpha, m, n)
		M_2 = RPY_Smith_M_matrix(beads_2, pointers_2, box_length, alpha, m, n)

		N = 3*len(beads_1)

		for i in range(N):
			for j in range(N):
				self.assertAlmostEqual(M_1[i][j], M_2[(i+3)%N][(j+3)%N], places = 7)		

#-------------------------------------------------------------------------------

class TestNativeBuffers(unittest.TestCase):

	def setUp(self):

		from pyBrown.bead import Bead
		self.beads = [Bead([0., 0., 0.], 1.), Bead([3., 1., 0.], 1.5), Bead([-9., 8., 1.], 0.75)]
		self.L = 20.

	def _check_buffer(self, result, shape):

		self.assertEqual(result.shape, shape)
		self.assertEqual(result.dtype, np.dtype(np.float64))
		self.assertTrue(result.flags.c_contiguous and result.flags.aligned and result.flags.writeable)
		self.assertTrue(result.flags.owndata)

	def test_empty_and_single_particle_buffers(self):

		from pyBrown.bead import compute_pointer_immobile_pbc_matrix, check_overlaps, build_connection_matrix
		from pyBrown.diffusion import RPY_M_matrix
		for beads in ([], self.beads[:1]):
			N = len(beads)
			p = compute_pointer_pbc_matrix(beads, self.L)
			self._check_buffer(p, (N, N, 3))
			np.testing.assert_array_equal(p, 0.)
			for M in (RPY_M_matrix(beads, p), RPY_Smith_M_matrix(beads, p, self.L, np.sqrt(np.pi), 1, 1)):
				self._check_buffer(M, (3*N, 3*N))
				if N:
					self.assertTrue(np.all(np.linalg.eigvalsh(M) > 0))
			R = JO_R_lubrication_correction_matrix(beads, p, 2., True)
			self._check_buffer(R, (3*N, 3*N))
			np.testing.assert_array_equal(R, 0.)
			self.assertFalse(check_overlaps(beads, self.L, 0., build_connection_matrix(beads)))
		for mobile, immobile in (([], self.beads), (self.beads, []), ([], [])):
			self._check_buffer(compute_pointer_immobile_pbc_matrix(mobile, immobile, self.L), (len(mobile), len(immobile), 3))

	def test_diffusion_with_strided_readonly_pointers(self):

		from pyBrown.diffusion import RPY_M_matrix
		p = compute_pointer_pbc_matrix(self.beads, self.L)
		storage = np.empty((3, 3, 6), dtype=np.float64)
		view = storage[:, :, ::2]
		view[:] = p
		view.flags.writeable = False
		functions = (lambda q: RPY_M_matrix(self.beads, q),
		             lambda q: RPY_Smith_M_matrix(self.beads, q, self.L, np.sqrt(np.pi), 1, 1),
		             lambda q: JO_R_lubrication_correction_matrix(self.beads, q, 2., True),
		             lambda q: JO_R_lubrication_correction_matrix(self.beads, q, 2., False))
		for function in functions:
			first = function(p)
			second = function(view)
			self._check_buffer(second, (9, 9))
			np.testing.assert_array_equal(first, second)
			self.assertFalse(np.shares_memory(first, second))
			saved = first.copy()
			second[:] = 0.
			np.testing.assert_array_equal(first, saved)
			np.testing.assert_array_equal(view, p)

	def test_geometry_and_overlap_buffers(self):

		from pyBrown.bead import compute_pointer_immobile_pbc_matrix, check_overlaps, build_connection_matrix, pointer_pbc
		from pyBrown.diffusion import JO_2B_R_matrix
		p = compute_pointer_pbc_matrix(self.beads, self.L)
		for i in range(3):
			for j in range(3):
				np.testing.assert_array_equal(p[i, j], pointer_pbc(self.beads[i], self.beads[j], self.L))
		rik = compute_pointer_immobile_pbc_matrix(self.beads[:2], self.beads[2:], self.L)
		self._check_buffer(rik, (2, 1, 3))
		np.testing.assert_array_equal(rik[:, 0], p[:2, 2])
		R = JO_2B_R_matrix(*self.beads[:2])
		self._check_buffer(R, (6, 6))
		np.testing.assert_array_equal(R, R.T)
		self.beads[1].r[:] = [19.5, 0., 0.]
		connections = build_connection_matrix(self.beads)
		strided = np.zeros((3, 6), dtype=np.intc)[:, ::2]
		strided[:] = connections
		self.assertTrue(check_overlaps(self.beads, self.L, 0., strided))
		strided[0, 1] = strided[1, 0] = 1
		strided.flags.writeable = False
		self.assertFalse(check_overlaps(self.beads, self.L, 0., strided))
		# Previous results own their memory and are not changed by subsequent calls.
		saved = p.copy()
		compute_pointer_pbc_matrix(self.beads, self.L)
		np.testing.assert_array_equal(p, saved)

	def test_contained_rpy_pair_after_off_axis_pair(self):

		from pyBrown.diffusion import RPY_M_matrix
		beads = [Bead([0., 0., 0.], 2.), Bead([4., 3., 1.], 1.), Bead([.1, .2, .3], .5)]
		p = compute_pointer_pbc_matrix(beads, self.L)
		M = RPY_M_matrix(beads, p)
		# The contained pair follows a general off-axis pair in the native loop.
		# Its off-diagonal entries must not inherit values from the previous pair.
		np.testing.assert_array_equal(M[:3, 6:9], np.eye(3) / (6 * np.pi * 2.))
		for m, n in ((0, 0), (1, 2), (2, 1)):
			M = RPY_Smith_M_matrix(beads, p, self.L, np.sqrt(np.pi), m, n)
			pair = [beads[0], beads[2]]
			ref = RPY_Smith_M_matrix(pair, compute_pointer_pbc_matrix(pair, self.L), self.L, np.sqrt(np.pi), m, n)
			np.testing.assert_array_equal(M[:3, 6:9], ref[:3, 3:6])

	def test_lubrication_pair_workspace_independence(self):

		beads = [Bead([0., 0., 0.], 1.), Bead([2.5001, 0., 0.], 1.5), Bead([1., 3., .5], .75)]
		p = compute_pointer_pbc_matrix(beads, self.L)
		for correction in (False, True):
			for cutoff in (.01, 2.):
				with self.subTest(correction=correction, cutoff=cutoff):
					R = JO_R_lubrication_correction_matrix(beads, p, cutoff, correction)
					expected = np.zeros_like(R)
					for j in range(len(beads)):
						for i in range(j+1, len(beads)):
							pair = [beads[j], beads[i]]
							q = compute_pointer_pbc_matrix(pair, self.L)
							block = JO_R_lubrication_correction_matrix(pair, q, cutoff, correction)
							indices = [3*j+k for k in range(3)] + [3*i+k for k in range(3)]
							expected[np.ix_(indices, indices)] += block
					np.testing.assert_array_equal(R, expected)

	def test_parallel_lubrication_preserves_serial_pair_order(self):

		# 42 beads enter the parallel branch when OMP_NUM_THREADS >= 2.
		# Serial two-bead calls provide the reference in the original order.
		rng = np.random.default_rng(42)
		L = 15.
		positions = np.array(list(np.ndindex(4, 4, 3)), dtype=float)[:42]
		positions *= 3.
		positions += rng.uniform(-.1, .1, positions.shape)
		beads = [Bead(r, a) for r, a in zip(positions, rng.uniform(.8, 1.4, len(positions)))]
		p = compute_pointer_pbc_matrix(beads, L)
		for correction in (False, True):
			for cutoff in (-1., .2, 2.):
				with self.subTest(correction=correction, cutoff=cutoff):
					expected = np.zeros((3*len(beads), 3*len(beads)))
					for j in range(len(beads)):
						for i in range(j+1, len(beads)):
							pair = [beads[j], beads[i]]
							q = compute_pointer_pbc_matrix(pair, L)
							block = JO_R_lubrication_correction_matrix(pair, q, cutoff, correction)
							indices = [3*j+k for k in range(3)] + [3*i+k for k in range(3)]
							expected[np.ix_(indices, indices)] += block
					for repeat in range(3):
						actual = JO_R_lubrication_correction_matrix(beads, p, cutoff, correction)
						np.testing.assert_array_equal(actual, expected)
						np.testing.assert_array_equal(actual, actual.T)

	def test_parallel_lubrication_multiple_batches(self):

		# More than 64 rows exercise scratch reuse, including a partial batch.
		beads = [Bead([3.*i, 0., 0.], 1.) for i in range(70)]
		L = 300.
		p = compute_pointer_pbc_matrix(beads, L)
		# Only adjacent particles are included (exact cutoff equality).
		cutoff = .5
		for correction in (False, True):
			expected = np.zeros((210, 210))
			for j in range(len(beads)-1):
				pair = beads[j:j+2]
				q = compute_pointer_pbc_matrix(pair, L)
				block = JO_R_lubrication_correction_matrix(pair, q, cutoff, correction)
				expected[3*j:3*j+6, 3*j:3*j+6] += block
			actual = JO_R_lubrication_correction_matrix(beads, p, cutoff, correction)
			np.testing.assert_array_equal(actual, expected)

	def test_pair_index_cache_does_not_cache_geometry(self):

		from pyBrown.diffusion import _pair_inputs
		rng = np.random.default_rng(912)
		# Change both particle count and geometry; include the uncached path.
		for N in (0, 1, 42, 42, 7, 42, 513, 42):
			beads = [Bead([0., 0., 0.], 1.)] * N
			p = rng.normal(size=(N, N, 6))[:, :, ::2]
			p.flags.writeable = False
			saved = p.copy()
			expected = -p[np.triu_indices(N, 1)]
			a, actual = _pair_inputs(beads, p)
			np.testing.assert_array_equal(actual, expected)
			np.testing.assert_array_equal(p, saved)
			self.assertFalse(np.shares_memory(actual, p))
			self.assertTrue(actual.flags.c_contiguous)

	def test_analytic_pair_resistance_against_dense_inverse(self):

		from pyBrown.diffusion import RPY_M_matrix, JO_2B_R_matrix
		# Exercise the private pair inverse through the public lubrication kernel.
		# Reference: construct the full mobility independently and invert with LAPACK.
		for scale in (1., 51.):
			for ai, aj in ((1., 1.), (.5, 2.), (2., .5), (.1, 1.), (1., .1)):
				for gap in (1e-8, 1e-4, .1, 1., 2.):
					for axis in ([1., 0., 0.], [0., 0., 1.], [2., -3., 1.]):
						with self.subTest(scale=scale, ai=ai, aj=aj, gap=gap, axis=axis):
							u = np.asarray(axis) / np.linalg.norm(axis)
							beads = [Bead([0., 0., 0.], ai*scale),
							         Bead(u*(ai+aj)*(1+gap)*scale, aj*scale)]
							p = compute_pointer_pbc_matrix(beads, 50.*scale)
							far = np.linalg.inv(RPY_M_matrix(beads, p))
							near = JO_2B_R_matrix(*beads)
							for correction in (False, True):
								if correction:
									# Project the resistance onto relative particle motion.
									I = np.eye(3)
									P = np.block([[I, -I], [-I, I]]) / 2
									expected = P @ near @ P - P @ far @ P
								else:
									expected = near - far
								actual = JO_R_lubrication_correction_matrix(beads, p, 3., correction)
								# Subtraction can cancel large terms; scale the absolute
								# tolerance by the underlying resistances, not the residual.
								atol = 5e-14 * max(np.max(np.abs(near)), np.max(np.abs(far)))
								np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=atol)

	def test_reject_invalid_buffer_sizes(self):

		from pyBrown.bead import check_overlaps
		from pyBrown.diffusion import RPY_M_matrix
		with self.assertRaises(ValueError):
			RPY_M_matrix(self.beads, np.zeros((2, 2, 3)))
		with self.assertRaises(ValueError):
			check_overlaps(self.beads, self.L, 0., np.zeros((2, 2), dtype=np.intc))
		with self.assertRaises(TypeError):
			check_overlaps(self.beads, self.L, 0., np.zeros((3, 3), dtype=np.float64))

#-------------------------------------------------------------------------------

if __name__ == '__main__':

	unittest.main()

#-------------------------------------------------------------------------------