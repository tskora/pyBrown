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
import copy as cp
import math
import json
import numpy as np
import os
import pickle
import shutil
import sys
sys.path.insert(0, os.path.abspath( os.path.join(os.path.dirname(__file__), '..') ))
import unittest
from itertools import product
from unittest.mock import patch

from scipy.constants import Boltzmann
from scipy.linalg.lapack import dpotrf, dposv

from pyBrown.bead import Bead, compute_pointer_pbc_matrix
from pyBrown.box import Box
from pyBrown.input import InputData
from pyBrown.diffusion import RPY_M_matrix, RPY_Smith_M_matrix, RPY_Beenakker_M_matrix, JO_R_lubrication_correction_matrix

#-------------------------------------------------------------------------------

LUBRICATED_MODES = ("rpy_lub", "rpy_smith_lub", "rpy_beenakker_lub")
ALL_MODES = ("nohi", "rpy", "rpy_smith", "rpy_beenakker") + LUBRICATED_MODES


class TestBox(unittest.TestCase):

	def setUp(self):

		self.mock_input = {"hydrodynamics": "nohi", "box_length": 35.0, "T": 298.0,
					  	   "viscosity": 0.01, "external_force": [0, 0, 0],
					  	   "immobile_labels": [], "propagation_scheme": "ermak",
					  	   "check_overlaps": True, "lennard_jones_6": False,
					  	   "lennard_jones_12": False, "energy_unit": "joule",
					  	   "custom_interactions": False, "debug": False, "verbose": False,
					  	   "overlap_treshold": 0.0, "max_move_attempts": 1000000,
						   "cichocki_correction": True}

		self.test_filename = 'test_box.txt'

	#---------------------------------------------------------------------------

	def test_removed_online_measurements_rejected(self):

		for key in ("measure_flux", "measure_concentration"):
			with self.subTest(key=key):
				inp = dict(self.mock_input, seed=3, **{key: {}})
				with open(self.test_filename, "w") as cfg:
					json.dump(inp, cfg)
				with self.assertRaisesRegex(ValueError, key):
					InputData(self.test_filename)
				with self.assertRaisesRegex(ValueError, key):
					Box([Bead(np.zeros(3), 1.)], inp)

	def test_legacy_measurement_flags_in_restart(self):

		b, _ = self._box_with_saved_matrices("rpy_lub")
		b.is_flux = b.is_concentration = False
		restored = pickle.loads(pickle.dumps(b))
		for key in ("is_flux", "is_concentration", "net_flux", "concentration"):
			self.assertFalse(hasattr(restored, key))
		for i in range(5):
			for box in (b, restored):
				box.propagate(1e-4, i%3==0, True, True)
			np.testing.assert_array_equal(b.N, restored.N)
			np.testing.assert_array_equal([x.r for x in b.beads], [x.r for x in restored.beads])
		for key in ("is_flux", "is_concentration"):
			setattr(b, key, True)
			with self.assertRaisesRegex(ValueError, "measurements were removed"):
				pickle.loads(pickle.dumps(b))
			setattr(b, key, False)

	def test_wall_translation_without_measurements(self):

		inp = dict(self.mock_input, seed=3, walls={"normal": [[1., 0., 0.]],
		                                          "plane_point": [[0., 0., 0.]]})
		b = Box([Bead([-2., 0., 0.], 0.5)], inp)
		b.crossed_wall = False
		b._translate_beads(np.array([.25, 0., 0.]))
		self.assertFalse(b.crossed_wall)
		b._translate_beads(np.array([2., 0., 0.]))
		self.assertTrue(b.crossed_wall)
		self.assertFalse(hasattr(b, "is_flux"))
		self.assertFalse(hasattr(b, "is_concentration"))

	def test_removed_measurements_cli_and_restart_protect_files(self):

		from pathlib import Path
		from tempfile import TemporaryDirectory
		from click.testing import CliRunner
		import runpy
		from pyBrown.output import write_to_restart_file
		root = Path(__file__).resolve().parents[1]
		runner = CliRunner()
		with TemporaryDirectory() as tmp:
			p = Path(tmp)
			xyz, enr, rst, cfg, st = [p / n for n in ("run.xyz", "run.enr", "run.rst", "run.json", "run.str")]
			st.write_text("sub A 1 0 0 0 1 0 2 0 1\n")
			inp = dict(self.mock_input, seed=3, dt=.01, number_of_steps=5, progress_bar=False,
			           input_str_filename=str(st), output_xyz_filename=str(xyz), output_enr_filename=str(enr),
			           output_rst_filename=str(rst), xyz_write_freq=1, enr_write_freq=1,
			           rst_write_freq=2, diff_freq=1, lub_freq=1, chol_freq=1)
			flx, con = p / "run.flx", p / "run.con"
			flx.write_text("old flux\n")
			con.write_text("old concentration\n")
			# Fresh BD/NAM inputs and both restart readers must reject before touching output.
			for key in ("measure_flux", "measure_concentration"):
				xyz.write_text("original trajectory\n")
				enr.write_text("original energy\n")
				cfg.write_text(json.dumps(dict(inp, **{key: {"output_flux_filename": str(flx),
				                                                       "output_concentration_filename": str(con)}})))
				for script in ("BD.py", "BD-NAM.py"):
					result = runner.invoke(runpy.run_path(str(root / script))["main"], [str(cfg)])
					self.assertIsInstance(result.exception, ValueError)
					self.assertIn(key, str(result.exception))
				b = Box([Bead(np.zeros(3), 1.)], inp)
				setattr(b, "is_flux" if key == "measure_flux" else "is_concentration", True)
				write_to_restart_file(str(rst), 0, 0, b, str(xyz), [str(enr)])
				for script in ("BD-restart.py", "BD-NAM-restart.py"):
					result = runner.invoke(runpy.run_path(str(root / script))["main"], [str(rst)])
					self.assertIsInstance(result.exception, ValueError)
					self.assertIn("measurements were removed", str(result.exception))
				self.assertEqual(xyz.read_text(), "original trajectory\n")
				self.assertEqual(enr.read_text(), "original energy\n")
				self.assertEqual(flx.read_text(), "old flux\n")
				self.assertEqual(con.read_text(), "old concentration\n")
			# Valid BD restart retains the energy record and reproduces the full trajectory.
			cfg.write_text(json.dumps(inp))
			result = runner.invoke(runpy.run_path(str(root / "BD.py"))["main"], [str(cfg)])
			self.assertEqual(result.exit_code, 0, repr(result.exception))
			# Checkpoint after step 4, then extend the trajectory from an old-format pickle.
			with rst.open("rb") as f:
				index, step, b, xyz_length, enr_length = [pickle.load(f) for _ in range(5)]
			b.is_flux = b.is_concentration = False
			b.inp["number_of_steps"] = 8
			with rst.open("wb") as f:
				for item in (index, step, b, xyz_length, enr_length):
					pickle.dump(item, f)
			xyz_before, enr_before = xyz.read_text(), enr.read_text()
			result = runner.invoke(runpy.run_path(str(root / "BD-restart.py"))["main"], [str(rst)])
			self.assertEqual(result.exit_code, 0, repr(result.exception))
			self.assertTrue(xyz.read_text().startswith(xyz_before))
			self.assertTrue(enr.read_text().startswith(enr_before))
			self.assertEqual(len(xyz.read_text().splitlines()), 8*3)
			self.assertEqual(len(enr.read_text().splitlines()), 9)
			resumed = xyz.read_bytes(), enr.read_bytes()
			cfg.write_text(json.dumps(dict(inp, number_of_steps=8)))
			result = runner.invoke(runpy.run_path(str(root / "BD.py"))["main"], [str(cfg)])
			self.assertEqual(result.exit_code, 0, repr(result.exception))
			self.assertEqual((xyz.read_bytes(), enr.read_bytes()), resumed)
			# NAM restart stream ends with pathway counts, not an energy record.
			nam_inp = dict(inp)
			del nam_inp["enr_write_freq"]
			b = Box([Bead(np.zeros(3), 1.)], nam_inp)
			b.is_flux = b.is_concentration = False
			b.end_simulation = True
			b.which_reaction_happened = "done"
			write_to_restart_file(str(rst), 0, 0, b, str(xyz), [], {"done": 0})
			result = runner.invoke(runpy.run_path(str(root / "BD-NAM-restart.py"))["main"], [str(rst)])
			self.assertEqual(result.exit_code, 0, repr(result.exception))
			self.assertIn("'done': 1", result.output)

	def test_legacy_divergence_option_in_json_and_box(self):

		for value in (False, True):
			with self.subTest(value=value):
				inp = dict(self.mock_input, seed=3, divergence_term=value)
				with open(self.test_filename, "w") as cfg:
					json.dump(inp, cfg)
				beads = [Bead(np.zeros(3), 1.)]
				keys = list(self.mock_input) + ["seed"]
				if value:
					with self.assertRaisesRegex(ValueError, "divergence_term"):
						InputData(self.test_filename, all_keywords=keys)
					with self.assertRaisesRegex(ValueError, "divergence_term"):
						Box(beads, inp)
				else:
					self.assertNotIn("divergence_term", InputData(self.test_filename, all_keywords=keys).input_data)
					self.assertNotIn("divergence_term", Box(beads, inp).inp)
				self.assertIs(inp["divergence_term"], value)

	def test_legacy_lubricated_restart(self):

		for hydro in LUBRICATED_MODES:
			with self.subTest(hydro=hydro):
				b, _ = self._box_with_saved_matrices(hydro)
				b.propagate(1e-4)
				b.inp["divergence_term"] = False
				restarted = pickle.loads(pickle.dumps(b))
				self.assertNotIn("divergence_term", restarted.inp)
				for i in range(6):
					for box in (b, restarted):
						box.propagate(1e-4, i%3==0, i%2==0, i%4==0)
					np.testing.assert_array_equal(b.N, restarted.N)
					np.testing.assert_array_equal([x.r for x in b.beads], [x.r for x in restarted.beads])
				b.inp["divergence_term"] = True
				with self.assertRaisesRegex(ValueError, "divergence_term"):
					pickle.loads(pickle.dumps(b))

	def test_seed_sync(self):

		self.mock_input["seed"] = 1

		beads = [ Bead(np.array([i, j, k], float), 0.1) for i in range(5) for j in range(5) for k in range(5) ]

		b = Box(beads, self.mock_input)

		for M in range(4, 20):

			for _ in range(M): b.propagate( 0.001 )

			with open(self.test_filename, 'wb') as test_file:

				pickle.dump(b, test_file)

			for _ in range(M//2): b.propagate( 0.001 )

			original = [ bead.r[i] for bead in b.beads for i in range(3) ]

			del b

			with open(self.test_filename, 'rb') as test_file:

				b = pickle.load(test_file)

			for _ in range(M//2): b.propagate( 0.001 )

			restarted = [ bead.r[i] for bead in b.beads for i in range(3) ]

			self.assertSequenceEqual( original, restarted )

	#---------------------------------------------------------------------------

	def test_seed_sync_implicit(self):

		self.mock_input["seed"] = None

		beads = [ Bead(np.array([i, j, k], float), 0.1) for i in range(5) for j in range(5) for k in range(5) ]

		b = Box(beads, self.mock_input)

		for M in range(4, 20):

			for _ in range(M): b.propagate( 0.001 )

			with open(self.test_filename, 'wb') as test_file:

				pickle.dump(b, test_file)

			for _ in range(M//2): b.propagate( 0.001 )

			original = [ bead.r[i] for bead in b.beads for i in range(3) ]

			del b

			with open(self.test_filename, 'rb') as test_file:

				b = pickle.load(test_file)

			for _ in range(M//2): b.propagate( 0.001 )

			restarted = [ bead.r[i] for bead in b.beads for i in range(3) ]

			self.assertSequenceEqual( original, restarted )

	#---------------------------------------------------------------------------

	def test_length_of_force_vector_with_immobile_particles(self):

		self.mock_input["seed"] = None

		beads = [ Bead(np.array([i, j, k], float), 0.1) for i in range(5) for j in range(5) for k in range(5) ]

		for i, bead in enumerate(beads):

			if i%5==0: bead.mobile = False

		b = Box(beads, self.mock_input)

		self.assertEqual( len(b.F), 3*(5*5*5-125/5) )

	#---------------------------------------------------------------------------

	def test_external_force_region(self):

		xFr = {"x": [2.5, 3.5], "y": [-1, 1], "z": [0.5, 2.5]}

		Fex = [7.0, 7.0, 7.0]

		self.mock_input["external_force_region"] = xFr

		self.mock_input["external_force"] = Fex

		self.mock_input["seed"] = 0

		beads = [ Bead(np.array([i, j, k], float), 0.1) for i in range(0,5)
														for j in range(0,5)
														for k in range(0,5) ]

		should_be = []

		for bead in beads:

			if bead.r[0] < xFr["x"][0] or bead.r[0] > xFr["x"][1]:
				should_be += [0.0, 0.0, 0.0]
				continue
			if bead.r[1] < xFr["y"][0] or bead.r[1] > xFr["y"][1]:
				should_be += [0.0, 0.0, 0.0]
				continue
			if bead.r[2] < xFr["z"][0] or bead.r[2] > xFr["z"][1]:
				should_be += [0.0, 0.0, 0.0]
				continue

			should_be += Fex

		b = Box(beads, self.mock_input)

		b.propagate(1e-20)

		self.assertSequenceEqual(should_be, list( b.F ))

	#---------------------------------------------------------------------------

	def test_external_force_region_scarce(self):

		xFr = {"x": [2.5, 3.5], "y": [-1, 1], "z": [0.5, 2.5]}

		Fex = [0.00007, 0.00008, 0.00009]

		dt = 1e-14

		self.mock_input["external_force_region"] = xFr

		self.mock_input["external_force"] = Fex

		self.mock_input["seed"] = 0

		self.mock_input["box_length"] = 75000000.0

		beads = [ Bead(np.array([3, 0, 2], float), 0.1), Bead(np.array([1, 0, 2], float), 0.1) ]

		initial = [ beads[i].r[j] for i in range(2) for j in range(3) ]

		b = Box(beads, self.mock_input)

		b.propagate(dt)

		np.random.seed(0)

		for _ in range(b.draw_count//6): test_displacement = np.random.normal(0.0, 1.0, 6)

		move_canceled_1 = beads[0].r - test_displacement[:3]*b.B[:3]*math.sqrt(2*dt) - dt / b.kBT * b.D[:3] * np.array(Fex)

		move_canceled_2 = beads[1].r - test_displacement[3:]*b.B[3:]*math.sqrt(2*dt)

		move_canceled = [*move_canceled_1, *move_canceled_2]

		for i in range(6): self.assertAlmostEqual(initial[i],move_canceled[i], places=15)

	#---------------------------------------------------------------------------

	def test_random_numbers(self):

		self.mock_input["seed"] = 0

		N = 100

		np.random.seed(0)

		beads = [ Bead(np.array([0.0, 0.0, 0.0], float), 1.0),
				  Bead(np.array([3.0, 0.0, 0.0], float), 1.0),
				  Bead(np.array([0.0, 3.0, 0.0], float), 1.0) ]

		ref = np.random.normal(0.0, 1.0, (N, 3*len(beads)))

		b = Box(beads, self.mock_input)

		for i in range(len(beads)):

			b._generate_random_vector()

			for j in range(3): self.assertEqual(b.N[j], ref[i][j])

			self.assertEqual(b.draw_count, (i+1)*3*len(beads))

	#---------------------------------------------------------------------------

	def test_ermak_nohi(self):

		self.mock_input["seed"] = 0

		self.mock_input["propagation_scheme"] = "ermak"

		self.mock_input["hydrodynamics"] = "nohi"

		Nit = 100

		coords = [-6.0, -3.0, 0.0, 3.0, 6.0]

		dt = 1e-10

		beads = [ Bead(np.array([x, y, z], float), 1.0) for x in coords for y in coords for z in coords ]

		beads_copy = cp.deepcopy( beads )

		np.random.seed( self.mock_input["seed"] )

		N = np.random.normal(0.0, 1.0, Nit*3*len(beads))

		b = Box(beads, self.mock_input)

		for iteration in range(Nit):

			pointers = compute_pointer_pbc_matrix(beads_copy, self.mock_input["box_length"])

			b.propagate(dt)

			D = Boltzmann * self.mock_input["T"] * 10**19 / ( 6.0 * np.pi * self.mock_input["viscosity"] ) * np.ones(3*len(beads))

			B = np.sqrt(D)

			Ni = N[3*iteration*len(beads):3*(iteration+1)*len(beads)]

			BX = B * Ni * math.sqrt(2*dt)

			for i in range(3*len(beads)): self.assertEqual(b.N[i], Ni[i])

			for i, bead in enumerate(beads_copy):

				bead.translate( BX[3*i:3*(i+1)] )

			for i in range(len(beads)):

				for j in range(3):

					self.assertEqual( beads[i].r[j], beads_copy[i].r[j] )

	#---------------------------------------------------------------------------

	def test_ermak_rpy(self):

		self.mock_input["seed"] = 0

		self.mock_input["propagation_scheme"] = "ermak"

		self.mock_input["hydrodynamics"] = "rpy"

		Nit = 100

		coords = [-3.0, 0.0, 3.0]

		dt = 1e-10

		beads = [ Bead(np.array([x, y, z], float), 1.0) for x in coords for y in coords for z in coords ]

		beads_copy = cp.deepcopy( beads )

		np.random.seed( self.mock_input["seed"] )

		N = np.random.normal(0.0, 1.0, Nit*3*len(beads))

		b = Box(beads, self.mock_input)

		for iteration in range(Nit):

			# pointers = [ [ pointer_pbc(beads_copy[i], beads_copy[j], self.mock_input["box_length"]) for i in range(len(beads)) ] for j in range(len(beads)) ]

			pointers = compute_pointer_pbc_matrix(beads_copy, self.mock_input["box_length"])

			b.propagate(dt)

			D = Boltzmann * self.mock_input["T"] * 10**19 / self.mock_input["viscosity"] * RPY_M_matrix(beads_copy, pointers)

			B = np.linalg.cholesky( D )

			Ni = N[3*iteration*len(beads):3*(iteration+1)*len(beads)]

			BX = B @ Ni * math.sqrt(2*dt)

			for i in range(3*len(beads)): self.assertEqual(b.N[i], Ni[i])

			for i, bead in enumerate(beads_copy):

				bead.translate( BX[3*i:3*(i+1)] )

			for i in range(len(beads)):

				for j in range(3):

					self.assertEqual( beads[i].r[j], beads_copy[i].r[j] )

	#---------------------------------------------------------------------------

	def test_ermak_rpy_smith(self):

		self.mock_input["seed"] = 0

		self.mock_input["propagation_scheme"] = "ermak"

		self.mock_input["hydrodynamics"] = "rpy_smith"

		self.mock_input["ewald_alpha"] = np.sqrt( np.pi )

		Nit = 100

		coords = [-3.0, 0.0, 3.0]

		dt = 1e-10

		for n in range(3):

			self.mock_input["ewald_real"] = n

			self.mock_input["ewald_imag"] = n

			beads = [ Bead(np.array([x, y, z], float), 1.0) for x in coords for y in coords for z in coords ]

			beads_copy = cp.deepcopy( beads )

			np.random.seed( self.mock_input["seed"] )

			N = np.random.normal(0.0, 1.0, Nit*3*len(beads))

			b = Box(beads, self.mock_input)

			for iteration in range(Nit):

				# pointers = [ [ pointer_pbc(beads_copy[i], beads_copy[j], self.mock_input["box_length"]) for i in range(len(beads)) ] for j in range(len(beads)) ]

				pointers = compute_pointer_pbc_matrix(beads_copy, self.mock_input["box_length"])

				b.propagate(dt)

				D = Boltzmann * self.mock_input["T"] * 10**19 / self.mock_input["viscosity"] * RPY_Smith_M_matrix(beads_copy, pointers, self.mock_input["box_length"], self.mock_input["ewald_alpha"], n, n)

				B = np.linalg.cholesky( D )

				Ni = N[3*iteration*len(beads):3*(iteration+1)*len(beads)]

				BX = B @ Ni * math.sqrt(2*dt)

				for i in range(3*len(beads)): self.assertEqual(b.N[i], Ni[i])

				for i, bead in enumerate(beads_copy):

					bead.translate( BX[3*i:3*(i+1)] )

				for i in range(len(beads)):

					for j in range(3):

						self.assertAlmostEqual( beads[i].r[j], beads_copy[i].r[j] )

	#---------------------------------------------------------------------------

	def test_midpoint_rpy_smith_lub(self):

		lubrication_cutoff = 10

		self.mock_input["seed"] = 0

		self.mock_input["propagation_scheme"] = "midpoint"

		self.mock_input["hydrodynamics"] = "rpy_smith_lub"

		self.mock_input["lubrication_cutoff"] = lubrication_cutoff

		self.mock_input["ewald_alpha"] = np.sqrt( np.pi )

		Nit = 100

		coords = [-2.2, 0.0, 2.2]

		ms = [ 2.0, 10.0, 100.0 ]

		dt = 1e-10

		for n in range(3):

			for m in ms:

				self.mock_input["ewald_real"] = n

				self.mock_input["ewald_imag"] = n

				self.mock_input["m_midpoint"] = m

				beads = [ Bead(np.array([x, y, z], float), 1.0) for x in coords for y in coords for z in coords ]

				beads_copy = cp.deepcopy( beads )

				np.random.seed( self.mock_input["seed"] )

				N = np.random.normal(0.0, 1.0, Nit*3*len(beads))

				b = Box(beads, self.mock_input)

				for iteration in range(Nit):

					# pointers = [ [ pointer_pbc(beads_copy[i], beads_copy[j], self.mock_input["box_length"]) for i in range(len(beads)) ] for j in range(len(beads)) ]

					pointers = compute_pointer_pbc_matrix(beads_copy, self.mock_input["box_length"])

					b.propagate(dt)

					Mff = RPY_Smith_M_matrix(beads_copy, pointers, self.mock_input["box_length"], self.mock_input["ewald_alpha"], n, n) * 10**19 / self.mock_input["viscosity"]

					Rff = np.linalg.inv(Mff)

					Rlc = JO_R_lubrication_correction_matrix(beads, pointers, lubrication_cutoff = lubrication_cutoff, cichocki_correction = self.mock_input["cichocki_correction"]) * self.mock_input["viscosity"] * 10**(-19)

					Rtot = Rlc + Rff

					Dtot = Boltzmann * self.mock_input["T"] * np.linalg.inv(Rtot)

					Btot = np.linalg.cholesky(Dtot)

					Ni = N[3*iteration*len(beads):3*(iteration+1)*len(beads)]

					BX = Btot @ Ni * math.sqrt(2*dt)

					for i in range(3*len(beads)): self.assertEqual(b.N[i], Ni[i])

					for i, bead in enumerate(beads_copy):

						bead.translate( BX[3*i:3*(i+1)] / m )

					pointers = compute_pointer_pbc_matrix(beads_copy, self.mock_input["box_length"])

					Mff_mid = RPY_Smith_M_matrix(beads_copy, pointers, self.mock_input["box_length"], self.mock_input["ewald_alpha"], n, n) * 10**19 / self.mock_input["viscosity"]

					Rff_mid = np.linalg.inv(Mff_mid)

					Rlc_mid = JO_R_lubrication_correction_matrix(beads, pointers, lubrication_cutoff = lubrication_cutoff, cichocki_correction = self.mock_input["cichocki_correction"]) * self.mock_input["viscosity"] * 10**(-19)

					Rtot_mid = Rlc_mid + Rff_mid

					Dtot_mid = Boltzmann * self.mock_input["T"] * np.linalg.inv(Rtot_mid)

					for i, bead in enumerate(beads_copy):

						bead.translate( BX[3*i:3*(i+1)] * (1.0 - 1.0/m) )

					Btot_mid = np.linalg.cholesky(Dtot_mid)

					BX_mid = Dtot_mid @ np.linalg.inv( np.transpose(Btot) ) @ Ni * math.sqrt(2*dt)

					BX_drift = ( BX_mid - BX ) * m / 2

					for i, bead in enumerate(beads_copy):

						bead.translate( BX_drift[3*i:3*(i+1)] )

					for i in range(len(beads)):

						for j in range(3):

							self.assertAlmostEqual( beads[i].r[j], beads_copy[i].r[j], places = 9 )

	#---------------------------------------------------------------------------

	def test_beenakker_input_and_diffusion(self):

		beads = [Bead([0., 0., 0.], 2.), Bead([4., 1., 0.], 1.5)]
		p = compute_pointer_pbc_matrix(beads, self.mock_input["box_length"])
		for hydro in ("rpy_beenakker", "rpy_beenakker_lub"):
			for scheme in ("midpoint", "ermak"):
				with self.subTest(hydro=hydro, scheme=scheme):
					inp = dict(self.mock_input, seed=7, hydrodynamics=hydro, propagation_scheme=scheme,
					           m_midpoint=100, lubrication_cutoff=2, ewald_alpha=1.6, ewald_real=2, ewald_imag=3)
					with open(self.test_filename, "w") as cfg:
						json.dump(inp, cfg)
					b = Box(cp.deepcopy(beads), InputData(self.test_filename).input_data)
					M = RPY_Beenakker_M_matrix(beads, p, b.box_length, 1.6, 2, 3) * 1e19 / b.viscosity
					if hydro.endswith("_lub"):
						lub = JO_R_lubrication_correction_matrix(beads, p, 2, True)
						self.assertGreater(np.linalg.norm(lub), 0.)
						M = np.linalg.inv(np.linalg.inv(M) + lub * b.viscosity / 1e19)
					with patch("pyBrown.box.RPY_Smith_M_matrix", side_effect=AssertionError("unexpected Smith call")):
						b.propagate(1e-4)
					np.testing.assert_allclose(b.D, b.kBT*M, rtol=2e-13, atol=1e-14)
					np.testing.assert_allclose(b.B @ b.B.T, b.D, rtol=2e-13, atol=1e-14)
					self.assertEqual(b.draw_count, 6)
		with self.assertRaisesRegex(ValueError, "hydrodynamics"):
			Box(beads, dict(self.mock_input, seed=7, hydrodynamics="rpybeenakker"))


	def test_reflection_options(self):
		for opts, reason in [({"collision_method": "retry"}, "collision_method"),
		                     ({"check_overlaps": False}, "check_overlaps"), ({"walls": {}}, "walls"),
		                     ({"max_move_attempts": 0}, "max_move_attempts"),
		                     ({"hydrodynamics": "rpy_lub", "overlap_treshold": -.01}, "overlap_treshold")]:
			inp = dict(self.mock_input, seed=5, collision_method="reflect")
			inp.update(opts)
			with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, reason):
				Box([Bead(np.zeros(3), 1.)], inp)

	def test_reflection_needs_updated_library(self):
		with patch("pyBrown.bead._first_contact", None):
			inp = dict(self.mock_input, seed=3)
			Box([Bead(np.zeros(3), 1.)], inp)
			with self.assertRaisesRegex(RuntimeError, "libpyBrown"):
				Box([Bead(np.zeros(3), 1.)], dict(inp, collision_method="reflect"))

	def test_refreshes_hi_on_reaction(self):
		for hydro, method in product(("rpy", "rpy_lub"), ("resample", "reflect")):
			with self.subTest(hydro=hydro, method=method):
				inp = dict(self.mock_input, seed=3, collision_method=method, hydrodynamics=hydro,
				           propagation_scheme="midpoint", m_midpoint=100, lubrication_cutoff=2)
				beads = [Bead([3.*i, 0., 0.], 1., label=label, bead_id=i)
				         for i, label in enumerate("ABCD")]
				b = Box(beads, inp)
				b.propagate(.0001)
				b.inp["reaction_configuration_strings"] = ["freeze | A+B->C | dist A B < 4 | freeze"]
				b._initialize_reactions()
				pos = np.array([v.r for v in beads[:2]])
				b.propagate(.0001, False, False, False)
				self.assertEqual(b.mobile_bead_indices, [2, 3])
				self.assertEqual(b.D.shape, (6, 6))
				self.assertEqual(b.draw_count, 18)
				np.testing.assert_array_equal(pos, [v.r for v in beads[:2]])
				np.testing.assert_allclose(b.B @ b.B.T, b.D, rtol=1e-12, atol=1e-14)

	def test_reflection_no_collision_matches_free_step(self):
		for hydro in ALL_MODES:
			for scheme in ("ermak", "midpoint"):
				with self.subTest(hydro=hydro, scheme=scheme):
					b, _ = self._box_with_saved_matrices(hydro)
					b.propagation_scheme = scheme
					r = cp.deepcopy(b)
					r.inp["collision_method"] = "reflect"
					for i in range(4):
						for box in (b, r):
							box.propagate(.0001, i%2 == 0, i != 3, True)
						np.testing.assert_array_equal(b.N, r.N)
						np.testing.assert_allclose([v.r for v in b.beads], [v.r for v in r.beads],
						                           rtol=0., atol=2.e-11)

	def test_reflection_ermak_full_hydrodynamic_response(self):
		# Prescribe a collision. A third, off-axis bead has a nonzero response.
		for hydro in ALL_MODES:
			with self.subTest(hydro=hydro):
				inp = dict(self.mock_input, seed=4, collision_method="reflect", hydrodynamics=hydro,
				           lubrication_cutoff=2, ewald_alpha=np.sqrt(np.pi), ewald_real=2, ewald_imag=2)
				x = np.array([[0., 0., 0.], [2.05, 0., 0.], [1., 3., 0.]])
				b = Box([Bead(r, 1.) for r in x], inp)
				v = np.zeros(9)
				v[0] = .1
				with patch.object(b, "_stochastic_product", return_value=v):
					b.propagate(.5, cholesky=False)
				D = b.D if b.D.ndim == 2 else np.diag(b.D)
				g = np.array([1., 0., 0., -1., 0., 0., 0., 0., 0.])
				expected = x.ravel() + v - .1*(D @ g)/(g @ D @ g)
				np.testing.assert_allclose(np.array([bead.r for bead in b.beads]).ravel(),
				                           expected, rtol=0., atol=1e-11)
				self.assertEqual(b.draw_count, 9)
				self.assertFalse(b._check_overlaps())
				if hydro != "nohi":
					np.testing.assert_allclose(b.B @ b.B.T, b.D, rtol=1e-12, atol=1e-14)
					self.assertGreater(np.linalg.norm(b.beads[2].r-x[2]), 1.e-6)

	def test_reflection_single_draw_and_restart(self):
		for hydro in ALL_MODES:
			for scheme in ("ermak", "midpoint"):
				with self.subTest(hydro=hydro, scheme=scheme):
					inp = dict(self.mock_input, seed=1, collision_method="reflect", hydrodynamics=hydro,
					           propagation_scheme=scheme, m_midpoint=100, overlap_treshold=.01,
					           lubrication_cutoff=2, ewald_alpha=np.sqrt(np.pi), ewald_real=2, ewald_imag=2)
					b = Box([Bead([0., 0., 0.], 1.), Bead([2.010001, 0., 0.], 1.)], inp)
					b.propagate(.0001)
					self.assertEqual(b.draw_count, 6)
					self.assertFalse(b._check_overlaps())
					r = pickle.loads(pickle.dumps(b))
					for i in range(6):
						for box in (b, r):
							box.propagate(.0001, i%3==0, i%2==0, i%4==0)
							self.assertFalse(box._check_overlaps())
						self.assertEqual(r.draw_count, 6*(i+2))
						np.testing.assert_array_equal([v.r for v in b.beads], [v.r for v in r.beads])

	def test_reflection_midpoint_predictor_is_safe_and_temporary(self):
		# The raw predictor moves 0.1 into a gap of 0.06. A failed
		# resistance solve must leave both coordinates and matrices intact.
		b, _ = self._box_with_saved_matrices("rpy_lub")
		b.inp.update(collision_method="reflect", overlap_treshold=.01)
		b.m_midpoint = 2
		b.beads[1].r[:] = [2.57, 0., 0.]
		b.F[:] = 0.
		start = [v.r.copy() for v in b.beads]
		b._compute_rij_matrix()
		b._compute_Dff_matrix()
		b._compute_Dtot_matrix(cholesky=True)
		saved = {key: (getattr(b, key), getattr(b, key).copy()) for key in ("D", "B", "Mff", "Rff", "R")}
		rij = b.rij
		def observe(z):
			self.assertFalse(b._check_overlaps())
			self.assertAlmostEqual(np.linalg.norm(b.beads[1].r-b.beads[0].r), 2.55, places=10)
			raise RuntimeError("predictor test")
		with patch.object(b, "_stochastic_product", return_value=np.array([.2, 0., 0., 0., 0., 0.])), \
		     patch.object(b, "_solve_midpoint_resistance", side_effect=observe):
			with self.assertRaisesRegex(RuntimeError, "predictor test"):
				b._reflected_step(.5, True, True, True)
		self._assert_matrices_restored(b, saved)
		self.assertIs(b.rij, rij)
		np.testing.assert_array_equal([v.r for v in b.beads], start)

	def test_reflection_includes_external_force_and_fixed_bead(self):
		for scheme in ("ermak", "midpoint"):
			inp = dict(self.mock_input, seed=1, collision_method="reflect",
			           propagation_scheme=scheme, m_midpoint=2, immobile_labels=["fixed"])
			beads = [Bead([0., 0., 0.], 1., label="fixed"), Bead([-3., 0., 0.], 1.)]
			b = Box(beads, inp)
			b.Fex = np.array([1.5*b.kBT/b.D[0], 0., 0.])
			with patch.object(b, "_stochastic_product", return_value=np.zeros(3)):
				b.propagate(1.)
			np.testing.assert_allclose(beads[1].r, [-2.5, 0., 0.], rtol=0., atol=1.e-12)
			np.testing.assert_array_equal(beads[0].r, np.zeros(3))
			self.assertEqual(b.draw_count, 3)

	def test_beenakker_cli_and_restart(self):

		from pathlib import Path
		from tempfile import TemporaryDirectory
		from click.testing import CliRunner
		import runpy
		root = Path(__file__).resolve().parents[1]
		runner = CliRunner()
		with TemporaryDirectory() as tmp:
			st, xyz, rst, cfg = [Path(tmp)/name for name in ("in.str", "out.xyz", "out.rst", "run.json")]
			st.write_text("sub A 1 0 0 0 1 0 2 0 1\nsub B 2 3 1 0 1 0 2 0 1\n")
			for hydro, method in (("rpy_beenakker", None), ("rpy_beenakker_lub", None),
			                      ("rpy_beenakker", "reflect"), ("rpy_beenakker_lub", "reflect")):
				with self.subTest(hydro=hydro, method=method):
					inp = dict(input_str_filename=str(st), output_xyz_filename=str(xyz),
					           output_rst_filename=str(rst), rst_write_freq=2, number_of_steps=5,
					           box_length=35., T=298., viscosity=0.01, dt=1e-4, seed=19,
					           hydrodynamics=hydro, propagation_scheme="midpoint", diff_freq=3)
					if method:
						inp["collision_method"] = method
					cfg.write_text(json.dumps(inp))
					run = runpy.run_path(str(root / "BD.py"))["main"]
					restart = runpy.run_path(str(root / "BD-restart.py"))["main"]
					result = runner.invoke(run, [str(cfg)])
					self.assertEqual(result.exit_code, 0, repr(result.exception))
					with rst.open("rb") as f:
						_, step, b = [pickle.load(f) for _ in range(3)]
					self.assertEqual((step, b.hydrodynamics, b.m_max, b.n_max), (4, hydro, 3, 3))
					self.assertEqual(b.alpha, np.sqrt(np.pi))
					self.assertEqual(b.inp["collision_method"], method or "resample")
					before = xyz.read_bytes()
					cfg.write_text(json.dumps({"collision_method": "reflect", "check_overlaps": False}))
					result = runner.invoke(restart, [str(rst), "-j", str(cfg)])
					self.assertIsInstance(result.exception, ValueError)
					self.assertEqual(before, xyz.read_bytes())
					cfg.write_text(json.dumps({"number_of_steps": 8}))
					result = runner.invoke(restart, [str(rst), "-j", str(cfg)])
					self.assertEqual(result.exit_code, 0, repr(result.exception))
					resumed = xyz.read_bytes()
					cfg.write_text(json.dumps(dict(inp, number_of_steps=8)))
					result = runner.invoke(run, [str(cfg)])
					self.assertEqual(result.exit_code, 0, repr(result.exception))
					self.assertEqual(xyz.read_bytes(), resumed)
					# NAM uses the same mode, but a reaction stops propagation.
					del inp["number_of_steps"]
					inp["reaction_configuration_strings"] = ["done | A+B->C | dist A B < 5 | end_simulation"]
					cfg.write_text(json.dumps(inp))
					result = runner.invoke(runpy.run_path(str(root / "BD-NAM.py"))["main"], [str(cfg)])
					self.assertEqual(result.exit_code, 0, repr(result.exception))
					self.assertIn("'done': 1", result.output)

	def test_midpoint_single_cholesky(self):

		for hydrodynamics in ("rpy", "rpy_lub", "rpy_smith_lub", "rpy_beenakker", "rpy_beenakker_lub"):
			with self.subTest(hydrodynamics=hydrodynamics):
				inp = dict(self.mock_input, seed=3, propagation_scheme="midpoint",
				           hydrodynamics=hydrodynamics, m_midpoint=100,
				           lubrication_cutoff=2, ewald_alpha=np.sqrt(np.pi),
				           ewald_real=1, ewald_imag=1)
				beads = [Bead(np.array([0., 0., 0.]), 1.), Bead(np.array([3., 1., 0.]), 1.)]
				b = Box(beads, inp)
				with patch.object(np.linalg, "cholesky", wraps=np.linalg.cholesky) as dense, \
				     patch("pyBrown.box.dpotrf", wraps=dpotrf) as resistance:
					b.propagate(1e-4)
					self.assertEqual(dense.call_count + resistance.call_count, 1)
					self.assertEqual(resistance.call_count, int(hydrodynamics.endswith("_lub")))
				np.testing.assert_allclose(b.B @ b.B.T, b.D, rtol=1e-12, atol=1e-14)

	def test_midpoint_nohi_matches_ermak(self):

		inp = dict(self.mock_input, seed=7, check_overlaps=False,
		           propagation_scheme="ermak", external_force=[1e-22, 2e-22, 0.])
		beads = [Bead(np.array([0., 0., 0.]), 1.), Bead(np.array([3., 1., 0.]), 1.5)]
		a = Box(cp.deepcopy(beads), inp)
		b = Box(cp.deepcopy(beads), dict(inp, propagation_scheme="midpoint", m_midpoint=100))
		for _ in range(10):
			a.propagate(1e-3)
			b.propagate(1e-3)
		np.testing.assert_allclose([bead.r for bead in a.beads], [bead.r for bead in b.beads], rtol=1e-12, atol=1e-12)
		self.assertEqual(a.draw_count, b.draw_count)

	def test_labels_initialization_and_refresh(self):

		beads = [Bead(np.array([0., 0., 0.]), 1., label="A", mobile=False),
		         Bead(np.array([3., 0., 0.]), 1., label="A"),
		         Bead(np.array([6., 0., 0.]), 1., label="B", mobile=False)]
		b = Box(beads, dict(self.mock_input, seed=1))
		for _ in range(2):
			self.assertEqual(b.labels, ["A", "B"])
			self.assertEqual(b.mobile_labels, ["A"])
			b._refresh_box()

	def test_midpoint_predictor_respects_attempt_limit(self):

		inp = dict(self.mock_input, seed=1, propagation_scheme="midpoint",
		           hydrodynamics="rpy", m_midpoint=100, max_move_attempts=3)
		b = Box([Bead(np.array([0., 0., 0.]), 1.), Bead(np.array([3., 0., 0.]), 1.)], inp)
		# Simulate a rejected predictor on every trial, without an unbounded loop.
		with patch.object(b, "_check_overlaps", side_effect=[True, True, True, RuntimeError("too many trials")]) as check:
			with self.assertRaisesRegex(AssertionError, "maximal number of move attempts"):
				b.propagate(1e-4)
			self.assertEqual(check.call_count, 3)

	def _box_with_saved_matrices(self, hydrodynamics):

		inp = dict(self.mock_input, seed=3, propagation_scheme="midpoint",
		           hydrodynamics=hydrodynamics, m_midpoint=100,
		           lubrication_cutoff=2, ewald_alpha=np.sqrt(np.pi),
		           ewald_real=1, ewald_imag=1, external_force=[1e-22, 2e-22, 0.])
		beads = [Bead(np.array([0., 0., 0.]), 1.), Bead(np.array([3., 1., 0.]), 1.5)]
		b = Box(beads, inp)
		if b.rij_is_needed:
			b._compute_rij_matrix()
		b._compute_Dff_matrix()
		names = ["D", "B"]
		if hydrodynamics.endswith("_lub"):
			b._compute_Dtot_matrix()
			names += ["Mff", "Rff", "R"]
		b._decompose_D_matrix()
		b._compute_forces()
		return b, {name: (getattr(b, name), getattr(b, name).copy()) for name in names}

	def _assert_matrices_restored(self, b, saved):

		for name, (original, values) in saved.items():
			self.assertIs(getattr(b, name), original, msg=name)
			np.testing.assert_array_equal(original, values, err_msg=name)

	def test_midpoint_lubrication_matches_explicit_predictor_inverse(self):

		# Reference the old full D* formula, including a nonuniform force.
		dt = .02
		for hydro in LUBRICATED_MODES:
			for rebuild_ff in (False, True):
				for forced in (False, True):
					with self.subTest(hydro=hydro, rebuild_ff=rebuild_ff, forced=forced):
						b, saved = self._box_with_saved_matrices(hydro)
						b.F = np.array([3., 0., -1., 0., 2., .5]) * 1e-20 if forced else np.zeros(6)
						ref = cp.deepcopy(b)
						start = np.array([bead.r for bead in b.beads]).ravel()
						m = b.m_midpoint
						N = ref.pseudorandom_number_generator.normal(size=6)
						deterministic = dt / b.kBT * b.D @ b.F
						noise = b.B @ N
						ref._translate_beads(deterministic / m)
						ref._translate_beads(noise * math.sqrt(2*dt) / m)
						ref._compute_rij_matrix()
						if rebuild_ff:
							ref._compute_Dff_matrix()
						ref._compute_Dtot_matrix()
						z = np.linalg.solve(b.B.T, N)
						drift = m * dt / (2*b.kBT) * (ref.D - b.D) @ b.F
						drift += m / 2 * math.sqrt(2*dt) * (ref.D @ z - noise)
						expected = start + deterministic + noise * math.sqrt(2*dt) + drift

						with patch("pyBrown.box.dposv", wraps=dposv) as solve:
							b._midpoint_step(dt, rebuild_ff, True, True)
						self.assertEqual(solve.call_count, 1)
						rhs = solve.call_args[0][1]
						self.assertEqual(rhs.shape, (6, 2) if forced else (6,))
						np.testing.assert_array_equal(b.N, N)
						actual = np.array([bead.r for bead in b.beads]).ravel()
						np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-13)
						self._assert_matrices_restored(b, saved)

	def test_lubrication_factor_matches_dense_cholesky(self):

		# A different square root would give the same covariance but change seeded paths.
		for hydro in LUBRICATED_MODES:
			for scheme in ("midpoint", "ermak"):
				with self.subTest(hydro=hydro, scheme=scheme):
					b, saved = self._box_with_saved_matrices(hydro)
					b.propagation_scheme = scheme
					with patch.object(np.linalg, "inv", side_effect=AssertionError("unexpected full inverse")):
						b.propagate(1e-4, build_Dff=False)
					np.testing.assert_array_equal(b.R, saved["R"][1])
					np.testing.assert_array_equal(b.B, np.tril(b.B))
					self.assertTrue(np.all(np.diag(b.B) > 0))
					np.testing.assert_allclose(b.D, saved["D"][1], rtol=1e-12, atol=1e-14)
					np.testing.assert_allclose(b.B, saved["B"][1], rtol=1e-12, atol=1e-14)
					np.testing.assert_allclose(b.B @ b.N, saved["B"][1] @ b.N, rtol=1e-12, atol=1e-14)

	def test_noise_tracks_diffusion_on_mixed_schedules(self):

		for hydro, scheme, method in product(ALL_MODES, ("ermak", "midpoint"), ("resample", "reflect")):
			with self.subTest(hydro=hydro, scheme=scheme, method=method):
				b, _ = self._box_with_saved_matrices(hydro)
				b.propagation_scheme = scheme
				b.inp["collision_method"] = method
				reference = cp.deepcopy(b)
				for i in range(7):
					ff, nf, chol = i % 2 == 0, i % 3 == 0, i % 5 == 0
					update = hydro != "nohi" and (nf if hydro in LUBRICATED_MODES else ff)
					D, B = b.D, b.B
					b.propagate(1e-4, ff, nf, chol)
					reference.propagate(1e-4, ff, nf, chol or update)
					if not update:
						self.assertIs(b.D, D)
						if not chol:
							self.assertIs(b.B, B)
					covariance = b.B**2 if hydro == "nohi" else b.B @ b.B.T
					np.testing.assert_allclose(covariance, b.D, rtol=1e-12, atol=1e-14)
					np.testing.assert_array_equal(b.N, reference.N)
					np.testing.assert_array_equal([v.r for v in b.beads], [v.r for v in reference.beads])

	def test_initial_frozen_step_builds_matching_matrices(self):

		for hydro in ("rpy", "rpy_lub"):
			with self.subTest(hydro=hydro):
				inp = dict(self.mock_input, seed=3, hydrodynamics=hydro, lubrication_cutoff=2)
				b = Box([Bead([0., 0., 0.], 1.), Bead([3., 1., 0.], 1.5)], inp)
				b.propagate(1e-4, False, False, False)
				np.testing.assert_allclose(b.B @ b.B.T, b.D, rtol=1e-12, atol=1e-14)

	def test_restart_repairs_stale_noise_before_frozen_step(self):

		for hydro in ("rpy", "rpy_lub"):
			with self.subTest(hydro=hydro):
				b, saved = self._box_with_saved_matrices(hydro)
				b.B *= .9
				with self.assertWarnsRegex(RuntimeWarning, "noise factor"):
					restarted = pickle.loads(pickle.dumps(b))
				np.testing.assert_array_equal(restarted.D, saved["D"][1])
				np.testing.assert_array_equal(restarted.B, saved["B"][1])
				b.B = saved["B"][1]
				for box in (b, restarted):
					box.propagate(1e-4, False, False, False)
				np.testing.assert_array_equal(b.N, restarted.N)
				np.testing.assert_array_equal([v.r for v in b.beads], [v.r for v in restarted.beads])

	def test_lubrication_refreshes_noise_even_when_cholesky_skipped(self):

		for hydro in LUBRICATED_MODES:
			with self.subTest(hydro=hydro):
				b, saved = self._box_with_saved_matrices(hydro)
				b.beads[1].translate(np.array([.1, -.2, .3]))
				with patch.object(np.linalg, "inv", side_effect=AssertionError("unexpected full inverse")):
					b.propagate(1e-4, build_Dff=False, build_Dnf=True, cholesky=False)
				self.assertFalse(np.array_equal(b.D, saved["D"][1]))
				np.testing.assert_allclose(b.D, b.kBT * np.linalg.inv(b.R), rtol=1e-12, atol=1e-14)
				np.testing.assert_allclose(b.B @ b.B.T, b.D, rtol=1e-12, atol=1e-14)
				D, R = b.D, b.R
				b.propagate(1e-4, build_Dff=False, build_Dnf=False, cholesky=True)
				self.assertIs(b.D, D)
				self.assertIs(b.R, R)
				np.testing.assert_allclose(b.B, np.linalg.cholesky(D), rtol=1e-12, atol=1e-14)

	def test_resistance_cholesky_fallback(self):

		b, saved = self._box_with_saved_matrices("rpy_lub")
		with patch("pyBrown.box.dpotrf", return_value=(None, 1)):
			b._compute_Dtot_matrix(cholesky=True)
		np.testing.assert_array_equal(b.B, saved["B"][1])
		np.testing.assert_array_equal(b.D, saved["D"][1])
		for bad in (np.zeros_like(b.R), -np.eye(len(b.R))):
			with patch.object(b, "_total_resistance_matrix", return_value=bad):
				with self.assertRaises(np.linalg.LinAlgError):
					b._compute_Dtot_matrix(cholesky=True)

	def test_midpoint_lubrication_factors_initial_resistance_once_on_retries(self):

		for hydro in LUBRICATED_MODES:
			with self.subTest(hydro=hydro):
				b, _ = self._box_with_saved_matrices(hydro)
				# Reject a predictor, then a completed step, then accept.
				with patch.object(b, "_check_overlaps", side_effect=[True, False, True, False, False]), \
				     patch.object(np.linalg, "inv", side_effect=AssertionError("unexpected full inverse")), \
				     patch("pyBrown.box.dpotrf", wraps=dpotrf) as factor, \
				     patch("pyBrown.box.dposv", wraps=dposv) as solve:
					b.propagate(1e-4, build_Dff=False, build_Dnf=True)
				self.assertEqual(factor.call_count, 1)
				np.testing.assert_array_equal(factor.call_args[0][0], b.R[::-1, ::-1])
				self.assertEqual(solve.call_count, 2)
				self.assertEqual(b.draw_count, 18)

	def test_midpoint_spd_solve_and_general_fallback(self):

		b, _ = self._box_with_saved_matrices("rpy_lub")
		z = np.arange(1., 7.)
		spd = np.diag(np.arange(2., 8.)) + np.ones((6, 6))
		indefinite = spd.copy()
		indefinite[0, 0] = -3.
		nonsymmetric = spd.copy()
		nonsymmetric[0, 1] += 2.
		for R, fallback in ((spd, False), (indefinite, True), (nonsymmetric, True)):
			for forced in (False, True):
				with self.subTest(fallback=fallback, forced=forced):
					b.F = np.arange(6.) * 1e-20 if forced else np.zeros(6)
					ref = R.copy()
					with patch.object(b, "_total_resistance_matrix", return_value=R), \
					     patch.object(np.linalg, "solve", wraps=np.linalg.solve) as general, \
					     patch("pyBrown.box.dposv", wraps=dposv) as positive:
						Mz, MF = b._solve_midpoint_resistance(z)
					self.assertEqual(positive.call_count, 1)
					self.assertEqual(general.call_count, int(fallback))
					np.testing.assert_array_equal(R, ref)
					np.testing.assert_allclose(Mz, np.linalg.solve(ref, z), rtol=1e-13, atol=1e-14)
					if forced:
						np.testing.assert_allclose(MF, np.linalg.solve(ref, b.F), rtol=1e-13, atol=1e-34)
					else:
						self.assertEqual(MF, 0.)
		with patch.object(b, "_total_resistance_matrix", return_value=np.zeros((6, 6))):
			with self.assertRaises(np.linalg.LinAlgError):
				b._solve_midpoint_resistance(z)

	def test_midpoint_skips_resistance_solve_when_lubrication_frozen(self):

		for hydro in LUBRICATED_MODES:
			for rebuild_ff in (False, True):
				with self.subTest(hydro=hydro, rebuild_ff=rebuild_ff):
					b, _ = self._box_with_saved_matrices(hydro)
					with patch("pyBrown.box.dposv", side_effect=AssertionError("unexpected SPD solve")), \
					     patch.object(np.linalg, "solve", side_effect=AssertionError("unexpected general solve")), \
					     patch.object(b, "_total_resistance_matrix", side_effect=AssertionError("unexpected rebuild")):
						b.propagate(1e-4, build_Dff=rebuild_ff, build_Dnf=False, cholesky=False)

	def test_midpoint_restores_matrix_references(self):

		for hydro in ALL_MODES:
			for build_Dff, build_Dnf in ((True, True), (False, True), (True, False), (False, False)):
				with self.subTest(hydro=hydro, build_Dff=build_Dff, build_Dnf=build_Dnf):
					b, saved = self._box_with_saved_matrices(hydro)
					# Reject one predictor and one final move before accepting a trial.
					with patch.object(b, "_check_overlaps", side_effect=[True, False, True, False, False]):
						b._midpoint_step(1e-4, build_Dff, build_Dnf, True)
					self._assert_matrices_restored(b, saved)
					self.assertEqual(b.draw_count, 18)

	def test_midpoint_reuses_products(self):

		for hydro in ALL_MODES:
			with self.subTest(hydro=hydro):
				b, saved = self._box_with_saved_matrices(hydro)
				# One rejected predictor, one rejected final move, one accepted move.
				with patch.object(b, "_check_overlaps", side_effect=[True, False, True, False, False]), \
				     patch.object(b, "_deterministic_displacement", wraps=b._deterministic_displacement) as deterministic, \
				     patch.object(b, "_stochastic_product", wraps=b._stochastic_product) as stochastic:
					b._midpoint_step(1e-4, True, True, True)
					self.assertEqual(deterministic.call_count, 1)
					self.assertEqual(stochastic.call_count, 3)
				self.assertEqual(b.draw_count, 18)
				self._assert_matrices_restored(b, saved)

	def test_ermak_reuses_products_on_rejection(self):

		for hydro in ALL_MODES:
			with self.subTest(hydro=hydro):
				b, saved = self._box_with_saved_matrices(hydro)
				with patch.object(b, "_check_overlaps", side_effect=[True, False]), \
				     patch.object(b, "_stochastic_product", wraps=b._stochastic_product) as stochastic:
					b._ermak_step(1e-4)
					self.assertEqual(stochastic.call_count, 2)
				self.assertEqual(b.draw_count, 12)
				self._assert_matrices_restored(b, saved)

	def test_geometry_updates_follow_hydrodynamic_flags(self):

		for hydro in ALL_MODES:
			for scheme in ("ermak", "midpoint"):
				for ff, nf in ((True, True), (False, True), (True, False), (False, False)):
					with self.subTest(hydro=hydro, scheme=scheme, ff=ff, nf=nf):
						b, _ = self._box_with_saved_matrices(hydro)
						b.propagation_scheme = scheme
						needed = hydro != "nohi" and (ff or (nf and hydro.endswith("_lub")))
						with patch.object(b, "_compute_rij_matrix", wraps=b._compute_rij_matrix) as rij:
							b.propagate(1e-4, build_Dff=ff, build_Dnf=nf)
							self.assertEqual(rij.call_count, int(needed) * (2 if scheme == "midpoint" else 1))

	def test_geometry_for_interactions_and_reactions(self):

		from types import SimpleNamespace
		from pyBrown.bead import compute_pointer_immobile_pbc_matrix
		for hydro in ("nohi", "rpy_lub"):
			for consumer in ("interactions", "reactions", None):
				with self.subTest(hydro=hydro, consumer=consumer):
					b, _ = self._box_with_saved_matrices(hydro)
					b.beads.append(Bead(np.array([0., 6., 0.]), 1., mobile=False))
					b._refresh_box()
					def check_geometry(**kwargs):
						np.testing.assert_array_equal(kwargs["pointers_mobile"], compute_pointer_pbc_matrix(b.mobile_beads, b.box_length))
						np.testing.assert_array_equal(kwargs["pointers_mobile_immobile"], compute_pointer_immobile_pbc_matrix(b.mobile_beads, b.immobile_beads, b.box_length))
						return 0.0
					if consumer == "interactions":
						b.interactions = [SimpleNamespace(compute_forces_and_energy=check_geometry)]
					elif consumer == "reactions":
						b.reactions = [SimpleNamespace(check_for_reactions=check_geometry, end_simulation=False, refresh_box=False)]
					# Normally these flags are set at initialization or refresh.
					b.rij_is_needed = b.rik_is_needed = hydro != "nohi" or consumer is not None
					with patch.object(b, "_compute_rij_matrix", wraps=b._compute_rij_matrix) as rij, \
					     patch.object(b, "_compute_rik_matrix", wraps=b._compute_rik_matrix) as rik:
						b.propagate(1e-4, build_Dff=False, build_Dnf=False)
						self.assertEqual(rij.call_count, int(consumer is not None))
						self.assertEqual(rik.call_count, int(consumer is not None))

	def tearDown(self):

		if os.path.exists('test_box.txt'):

			os.remove('test_box.txt')

#-------------------------------------------------------------------------------

if __name__ == '__main__':

	unittest.main()

#-------------------------------------------------------------------------------
