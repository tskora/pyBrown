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


"""Regression tests for the WCA pair law and its batched accumulator."""

import json
import math
from pathlib import Path
import pickle
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyBrown.bead import Bead, compute_pointer_immobile_pbc_matrix, compute_pointer_pbc_matrix
from pyBrown.box import Box
from pyBrown.input import normalize_simulation_options
from pyBrown.interactions import (LJ_6_12_energy, LJ_6_12_force, WCA_energy, WCA_force,
                                  kcal_per_mole_to_joule, set_interactions)


OPTIONS = dict(wca=True, lennard_jones_6=False, lennard_jones_12=False,
               custom_interactions=False, box_length=20.)


def pair():
    # The minimum-image distance is 3 Å, sigma is 3 Å and epsilon is 0.5.
    return [Bead([8.5, 0., 0.], 0.75, 'A', 1., 0.25, bead_id=8),
            Bead([-8.5, 0., 0.], 1.25, 'B', 2., 1., bead_id=31)]


def evaluate(beads, **kwargs):
    opts = dict(OPTIONS, **kwargs)
    mobile = [b for b in beads if b.mobile]
    fixed = [b for b in beads if not b.mobile]
    rij = compute_pointer_pbc_matrix(mobile, opts['box_length'])
    rik = compute_pointer_immobile_pbc_matrix(mobile, fixed, opts['box_length'])
    original = np.arange(3 * len(mobile), dtype=float) / 8.
    force = original.copy()
    energy = sum(term.compute_forces_and_energy(mobile, rij, force, fixed, rik)
                 for term in set_interactions(opts, beads))
    return energy, (force - original).reshape(-1, 3)


class TestWCA(unittest.TestCase):

    def test_pbc_mixing_units_and_mobility(self):
        for ma in (True, False):
            for mb in (True, False):
                a, b = pair()
                a.mobile, b.mobile = ma, mb
                e, f = evaluate([a, b])
                self.assertEqual(e, 0.5 if ma or mb else 0.)
                expected = np.array([[-4., 0., 0.], [4., 0., 0.]])
                np.testing.assert_array_equal(f, expected[[ma, mb]])
                self.assertEqual(evaluate([b, a])[0], e)
                np.testing.assert_array_equal(evaluate([b, a])[1], f[::-1])

    def test_shift_and_force_match_lj_below_cutoff(self):
        a, b = pair()
        for alpha in (1.5, 4., 8.):
            for r in (2.7, 3., 3.2, 3.35):
                p = np.array([r, 0., 0.])
                reference = LJ_6_12_energy(a, b, p, alpha) + alpha * 0.5 / 4.
                self.assertAlmostEqual(WCA_energy(a, b, p, alpha), reference)
                np.testing.assert_allclose(WCA_force(a, b, p, alpha),
                                           LJ_6_12_force(a, b, p, alpha), rtol=2e-13)
                a.r[:] = 0.
                b.r[:] = p
                energy, force = evaluate([a, b], lennard_jones_alpha=alpha)
                self.assertAlmostEqual(energy, reference)
                np.testing.assert_allclose(force[0], WCA_force(a, b, p, alpha))
                np.testing.assert_allclose(force[1], -force[0], atol=1e-14)
                self.assertLess(force[0, 0], 0.)

    def test_cutoff_and_continuity(self):
        a, b = pair()
        a.r[:] = 0.
        rc = 2.**(1/6) * 3.
        for r in (rc, np.nextafter(rc, np.inf), 1.1 * rc, 7.):
            b.r[0] = r
            self.assertEqual(WCA_energy(a, b, b.r), 0.)
            np.testing.assert_array_equal(WCA_force(a, b, b.r), 0.)
            energy, force = evaluate([a, b])
            self.assertEqual(energy, 0.)
            np.testing.assert_array_equal(force, 0.)
        # The curvature just below the minimum is 72 epsilon / rc**2.
        for h in (1e-6, 1e-8):
            b.r[0] = rc - h
            k = 72 * 0.5 / rc**2
            e, f = evaluate([a, b])
            self.assertAlmostEqual(e / (0.5 * k * h**2), 1., delta=5e-6)
            self.assertAlmostEqual(f[0, 0] / (-k * h), 1., delta=5e-6)

    def test_force_against_cartesian_gradient(self):
        rng = np.random.default_rng(358)
        a, b = pair()
        for _ in range(24):
            p = rng.normal(size=3)
            p *= rng.uniform(2.6, 3.33) / np.linalg.norm(p)

            def reference(x):
                q = 3. / np.linalg.norm(x)
                return 2. * (q**12 - q**6) + 0.5

            h = 2e-6
            # Shifting bead 1 by +d changes the pointer by -d.
            gradient = [(reference(p+d) - reference(p-d)) / (2*h) for d in h*np.eye(3)]
            f = WCA_force(a, b, p)
            np.testing.assert_allclose(f, gradient, rtol=2e-7, atol=3e-9)
            np.testing.assert_allclose(f, -WCA_force(b, a, -p))
            np.testing.assert_allclose(np.cross(p, f), 0., atol=1e-13)

    def test_many_neighbors_and_multiple_blocks(self):
        # More than two strips of the mobile matrix. Check both triangular
        # and rectangular traversal against a scalar minimum-image reference.
        rng = np.random.default_rng(79)
        length = 21.
        grid = np.indices((7, 7, 7)).reshape(3, -1).T
        beads = [Bead(3.*x - 9. + rng.uniform(-0.2, 0.2, 3), 0.8,
                      hard_core_radius=rng.uniform(1., 1.9), epsilon_LJ=rng.uniform(0., 1.),
                      mobile=(i % 5 != 0)) for i, x in enumerate(grid)]
        e, f = evaluate(beads, box_length=length)
        expected = np.zeros((len(beads), 3))
        energy = 0.
        for i, a in enumerate(beads):
            for j, b in enumerate(beads[:i]):
                if not (a.mobile or b.mobile):
                    continue
                p = b.r - a.r
                p -= length * np.rint(p / length)
                if np.linalg.norm(p) >= 2.**(1/6) * (a.hard_core_radius + b.hard_core_radius):
                    continue
                energy += LJ_6_12_energy(a, b, p, 4.) + math.sqrt(a.epsilon_LJ*b.epsilon_LJ)
                force = LJ_6_12_force(a, b, p, 4.)
                expected[i] += force
                expected[j] -= force
        np.testing.assert_allclose(e, energy, rtol=2e-13)
        np.testing.assert_allclose(f, expected[[b.mobile for b in beads]], rtol=1e-12, atol=2e-12)

    def test_zero_weight_and_coincident_centers(self):
        a, b = pair()
        b.r[:] = a.r
        with np.errstate(all='raise'):
            with self.assertRaisesRegex(ValueError, 'coincident'):
                evaluate([a, b])
            with self.assertRaisesRegex(ValueError, 'coincident'):
                WCA_force(a, b, np.zeros(3))
            with self.assertRaisesRegex(ValueError, 'finite'):
                WCA_energy(a, b, [np.nan, 0., 0.])
            a.epsilon_LJ = 0.
            self.assertEqual(WCA_energy(a, b, np.zeros(3)), 0.)
            e, f = evaluate([a, b])
            self.assertEqual(e, 0.)
            np.testing.assert_array_equal(f, 0.)

    def test_bonded_pair_still_feels_wca(self):
        a, b = pair()
        a.bonded_with.append(b.bead_id)
        a.bonded_how[b.bead_id] = [2., 3.]
        e, f = evaluate([a, b])
        self.assertEqual(e, 0.5 + 1.5)
        np.testing.assert_array_equal(f, [[-1., 0., 0.], [1., 0., 0.]])

    def test_no_double_counting_or_invalid_inputs(self):
        for patch in (dict(lennard_jones_6=True), dict(lennard_jones_12=True),
                      dict(lennard_jones_6=True, lennard_jones_12=True),
                      dict(wca='false'), dict(wca=1), dict(lennard_jones_alpha=-2.),
                      dict(lennard_jones_alpha=0.), dict(lennard_jones_alpha=np.nan)):
            opts = dict(OPTIONS, **patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                normalize_simulation_options(opts)
            with self.assertRaises(ValueError):
                set_interactions(opts, pair())
        for field in ('hard_core_radius', 'epsilon_LJ'):
            for value in (-1., np.nan, np.inf):
                a, b = pair()
                setattr(a, field, value)
                with self.assertRaisesRegex(ValueError, 'WCA'):
                    set_interactions(OPTIONS, [a, b])

    def test_legacy_lj_retains_attraction(self):
        old = dict(OPTIONS, lennard_jones_6=True, lennard_jones_12=True,
                   lennard_jones_alpha=4.)
        del old['wca']
        a, b = pair()
        b.r[0] = -7.5
        lj, = set_interactions(old, [a, b])
        self.assertIs(lj.force, LJ_6_12_force)
        energy, force = evaluate([a, b], wca=False, **old)
        self.assertLess(energy, 0.)
        self.assertGreater(force[0, 0], 0.)
        self.assertEqual(evaluate([a, b])[0], 0.)

    def test_hard_core_checks_remain_independent(self):
        settings = dict(OPTIONS, T=298., viscosity=0.01, seed=22, hydrodynamics='nohi',
                        propagation_scheme='ermak', immobile_labels=[], check_overlaps=True,
                        overlap_treshold=0., max_move_attempts=1000, external_force=[0.]*3,
                        energy_unit='kcal/mol', debug=False, verbose=False)
        a, b = pair()
        a.a = b.a = 1.5
        with self.assertRaisesRegex(AssertionError, 'overlaps'):
            Box([a, b], settings)
        box = Box([a, b], dict(settings, check_overlaps=False))
        box.propagate(1e-5)
        self.assertEqual(box.E, 0.5)

    def test_driver_restart_and_reaction(self):
        root = Path(__file__).resolve().parents[1]
        runner = CliRunner()
        run = runpy.run_path(str(root / 'BD.py'))['main']
        restart = runpy.run_path(str(root / 'BD-restart.py'))['main']
        nam = runpy.run_path(str(root / 'BD-NAM.py'))['main']
        with TemporaryDirectory() as tmp:
            st, cfg, xyz, enr, rst = [Path(tmp) / ('pair.' + ext)
                                      for ext in ('str', 'json', 'xyz', 'enr', 'rst')]
            st.write_text('sub A 8 8.5 0 0 0.75 0 2 0.25 1\nsub B 31 -8.5 0 0 1.25 0 4 1 1\n')
            settings = dict(input_str_filename=str(st), output_xyz_filename=str(xyz),
                            box_length=20., T=298., viscosity=0.01, dt=0.001, seed=13,
                            wca=True, energy_unit='kcal/mol')
            cfg.write_text(json.dumps(dict(settings, output_enr_filename=str(enr),
                                           output_rst_filename=str(rst), enr_write_freq=1,
                                           number_of_steps=8, rst_write_freq=5)))
            result = runner.invoke(run, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertEqual(float(enr.read_text().splitlines()[1].split()[-1]), 0.5)
            expected = xyz.read_bytes(), enr.read_bytes()
            # A patch must not relabel an already constructed pair evaluator,
            # or truncate the two frames after the most recent checkpoint.
            for patch in (dict(wca=False), dict(lennard_jones_alpha=2.), dict(lennard_jones_6=True)):
                cfg.write_text(json.dumps(patch))
                result = runner.invoke(restart, [str(rst), '-j', str(cfg)])
                self.assertIsInstance(result.exception, ValueError)
                self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            result = runner.invoke(restart, [str(rst)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            rule = 'capture | A+B->C | dist A B < 4 | end_simulation'
            cfg.write_text(json.dumps(dict(settings, reaction_configuration_strings=[rule])))
            result = runner.invoke(nam, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertIn("'capture': 1", result.output)

    def test_midpoint_force_units_and_restart(self):
        settings = dict(OPTIONS, T=298., viscosity=0.01, seed=13, hydrodynamics='rpy',
                        propagation_scheme='midpoint', m_midpoint=100, immobile_labels=[],
                        check_overlaps=True, overlap_treshold=0., max_move_attempts=1000,
                        external_force=[0., 0., 0.], energy_unit='kcal/mol',
                        debug=False, verbose=False)
        box = Box(pair(), settings)
        box.propagate(1e-5)
        self.assertEqual(box.E, 0.5)
        np.testing.assert_allclose(box.F / kcal_per_mole_to_joule(1.), [-4., 0., 0., 4., 0., 0.])
        resumed = pickle.loads(pickle.dumps(box))
        for _ in range(3):
            box.propagate(1e-5)
            resumed.propagate(1e-5)
            self.assertEqual(box.E, resumed.E)
            np.testing.assert_array_equal([b.r for b in box.beads], [b.r for b in resumed.beads])


if __name__ == '__main__':
    unittest.main()
