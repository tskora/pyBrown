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


"""Physical and integration checks for finite-range Lennard-Jones terms."""

from itertools import product
import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
import warnings

from click.testing import CliRunner
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyBrown.bead import Bead, compute_pointer_immobile_pbc_matrix, compute_pointer_pbc_matrix
from pyBrown.interactions import (LJ_6_attractive_energy, LJ_6_attractive_force,
                                  LJ_12_repulsive_energy, LJ_12_repulsive_force,
                                  LJ_6_12_energy, LJ_6_12_force, set_interactions,
                                  WCA_energy, WCA_force)


TERMS = {(True, False): (LJ_6_attractive_energy, LJ_6_attractive_force),
         (False, True): (LJ_12_repulsive_energy, LJ_12_repulsive_force),
         (True, True): (LJ_6_12_energy, LJ_6_12_force)}
METHODS = ('truncate', 'shift', 'switch')
BOTH = (True, True)
ALPHA = 3.2


def cutoff(method, unit='sigma'):
    # Equivalent ranges for the pair with sigma = 3 Å.
    scale = 3. if unit == 'angstrom' else 1.
    result = dict(method=method, distance=2.5*scale, unit=unit)
    if method == 'switch':
        result['switch_from'] = 2.*scale
    return result


def pair():
    return (Bead([0., 0., 0.], 0.75, 'A', 1., 0.25, bead_id=8),
            Bead([6.75, 0., 0.], 1.25, 'B', 2., 1., bead_id=31))


def options(spec, powers=BOTH):
    return dict(lennard_jones_6=powers[0], lennard_jones_12=powers[1],
                lennard_jones_alpha=ALPHA, lennard_jones_cutoff=spec,
                box_length=24., custom_interactions=False)


def compute(beads, spec, powers=BOTH):
    settings = options(spec, powers)
    term, = set_interactions(settings, beads)
    moving = [b for b in beads if b.mobile]
    fixed = [b for b in beads if not b.mobile]
    rij = compute_pointer_pbc_matrix(moving, 24.)
    rik = compute_pointer_immobile_pbc_matrix(moving, fixed, 24.)
    initial = np.full(3*len(moving), 0.125)
    f = initial.copy()
    u = term.compute_forces_and_energy(moving, rij, f, fixed, rik)
    return u, (f - initial).reshape(-1, 3)


def reference_energy(x, powers, method):
    """Independent scalar reference for sigma = 3 Å, epsilon = 0.5."""
    def bare(r):
        return ALPHA * 0.5 * (powers[1]*(3./r)**12 - powers[0]*(3./r)**6)

    r = np.linalg.norm(x)
    if r >= 7.5:
        return 0.
    if method == 'shift':
        return bare(r) - bare(7.5)
    if method == 'switch' and r > 6.:
        t = (r - 6.) / 1.5
        return bare(r) * (1. - 10.*t**3 + 15.*t**4 - 6.*t**5)
    return bare(r)


class TestLJCutoff(unittest.TestCase):

    def test_energy_and_cartesian_gradient_for_every_combination(self):
        a, b = pair()
        direction = np.array([2., -3., 6.]) / 7.
        h = 2.e-5
        for powers, method, unit in product(TERMS, METHODS, ('angstrom', 'sigma')):
            spec = cutoff(method, unit)
            energy, force = TERMS[powers]
            for r in (2.9, 4., 6., 6.22, 6.75, 7.21, 8.):
                with self.subTest(powers=powers, method=method, unit=unit, r=r):
                    b.r[:] = direction * r
                    expected = reference_energy(b.r, powers, method)
                    # Moving bead 1 by +d changes the pointer by -d.
                    gradient = [(reference_energy(b.r+d, powers, method) -
                                 reference_energy(b.r-d, powers, method))/(2*h)
                                for d in h*np.eye(3)]
                    self.assertAlmostEqual(energy(a, b, b.r, ALPHA, spec), expected, places=13)
                    actual = force(a, b, b.r, ALPHA, spec)
                    np.testing.assert_allclose(actual, gradient, rtol=2.e-7, atol=1.e-11)
                    u, f = compute([a, b], spec, powers)
                    self.assertAlmostEqual(u, expected, places=13)
                    np.testing.assert_allclose(f[0], actual, atol=2.e-14)
                    np.testing.assert_allclose(f[0] + f[1], 0., atol=2.e-14)

    def test_exact_cutoff_and_one_sided_limits(self):
        a, b = pair()
        for method, unit in product(METHODS, ('angstrom', 'sigma')):
            spec = cutoff(method, unit)
            for r in (7.5, np.nextafter(7.5, np.inf), 9.):
                b.r[0] = r
                for powers, (energy, force) in TERMS.items():
                    self.assertEqual(energy(a, b, b.r, ALPHA, spec), 0.)
                    np.testing.assert_array_equal(force(a, b, b.r, ALPHA, spec), 0.)
                    u, f = compute([a, b], spec, powers)
                    self.assertEqual(u, 0.)
                    np.testing.assert_array_equal(f, 0.)
            b.r[0] = 7.5 - 1.e-6
            u, f = compute([a, b], spec)
            raw = LJ_6_12_force(a, b, b.r, ALPHA)
            if method == 'switch':
                self.assertLess(abs(u), 1.e-18)
                self.assertLess(abs(f[0, 0]), 2.e-12)
                self.assertLess(u, 0.)
                self.assertGreater(f[0, 0], 0.)
            else:
                np.testing.assert_allclose(f[0], raw, atol=1.e-15)
                if method == 'shift':
                    self.assertLess(abs(u), 1.e-8)
                else:
                    self.assertGreater(abs(u), 1.e-3)

    def test_switch_keeps_force_up_to_start_and_uses_product_rule(self):
        a, b = pair()
        spec = cutoff('switch')
        for r in (3., 5., 6., 6. + 1.e-8):
            b.r[0] = r
            u, f = compute([a, b], spec)
            self.assertAlmostEqual(u, LJ_6_12_energy(a, b, b.r, ALPHA))
            np.testing.assert_allclose(f[0], LJ_6_12_force(a, b, b.r, ALPHA), atol=1.e-14)
        b.r[0] = 6.75
        u, f = compute([a, b], spec)
        raw_u = LJ_6_12_energy(a, b, b.r, ALPHA)
        raw_f = LJ_6_12_force(a, b, b.r, ALPHA)[0]
        self.assertAlmostEqual(u, 0.5*raw_u)
        self.assertAlmostEqual(f[0, 0], 0.5*raw_f - 1.875*raw_u/1.5)

    def test_shift_at_minimum_reproduces_wca(self):
        a, b = pair()
        spec = dict(method='shift', unit='sigma', distance=2.**(1/6))
        for r in (2.7, 3., 3.2, 3.*2.**(1/6), 4.):
            b.r[0] = r
            u, f = compute([a, b], spec)
            self.assertAlmostEqual(u, WCA_energy(a, b, b.r, ALPHA))
            np.testing.assert_allclose(f[0], WCA_force(a, b, b.r, ALPHA), atol=2.e-14)

    def test_pair_dependent_cutoff_across_wrapped_and_fixed_sites(self):
        # Both neighbors are 6.75 Å away. The pair diameters are 3 and
        # 2 Å. At 2.5 sigma only B contributes, at 7.5 Å both do.
        a, b = pair()
        a.r[0], b.r[0] = 9., -8.25
        c = Bead([2.25, 0., 0.], 0.6, 'C', 1., 1., bead_id=12)
        for method, unit in product(METHODS, ('angstrom', 'sigma')):
            spec = cutoff(method, unit)
            for active in product((False, True), repeat=3):
                a.mobile, b.mobile, c.mobile = active
                u, f = compute([a, b, c], spec)
                expected = np.zeros((3, 3))
                energy = 0.
                for j, neighbor, p in ((1, b, np.array([6.75, 0., 0.])),
                                       (2, c, np.array([-6.75, 0., 0.]))):
                    if not (a.mobile or neighbor.mobile) or (j == 2 and unit == 'sigma'):
                        continue
                    energy += LJ_6_12_energy(a, neighbor, p, ALPHA, spec)
                    force = LJ_6_12_force(a, neighbor, p, ALPHA, spec)
                    expected[0] += force
                    expected[j] -= force
                self.assertAlmostEqual(u, energy)
                np.testing.assert_allclose(f, expected[list(active)], atol=1.e-15)

    def test_range_warning_only_for_interacting_pairs(self):
        a, b = pair()
        opts = options(cutoff('shift'))
        opts['box_length'] = 14.
        with self.assertWarnsRegex(RuntimeWarning, 'half the box'):
            set_interactions(opts, [a, b])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            set_interactions(opts, [a])
            set_interactions(dict(opts, box_length=15.), [a, b])
            a.mobile = b.mobile = False
            set_interactions(opts, [a, b])
            b.mobile, a.epsilon_LJ = True, 0.
            set_interactions(opts, [a, b])

    def test_singular_and_disabled_pairs(self):
        a, b = pair()
        b.r[:] = a.r
        spec = cutoff('switch', 'angstrom')
        with np.errstate(all='raise'):
            with self.assertRaisesRegex(ValueError, 'coincident'):
                compute([a, b], spec)
            off, = set_interactions(dict(options(spec), lennard_jones_alpha=0.), [a, b])
            f = np.zeros(6)
            rij = compute_pointer_pbc_matrix([a, b], 24.)
            self.assertEqual(off.compute_forces_and_energy([a, b], rij, f), 0.)
            np.testing.assert_array_equal(f, 0.)
            a.epsilon_LJ = 0.
            self.assertEqual(compute([a, b], spec)[0], 0.)
            a.epsilon_LJ = 1.
            a.hard_core_radius = b.hard_core_radius = 0.
            self.assertEqual(compute([a, b], spec)[0], 0.)

    def test_invalid_cutoff_and_conflicts(self):
        switch = cutoff('switch')
        for bad in (None, {}, True, 2.5, '2.5', dict(switch, unit='nm'),
                    dict(switch, method='unknown'), dict(switch, distance=math.inf),
                    dict(switch, distance=-1.), dict(switch, distance=0.),
                    dict(switch, switch_from=False), dict(switch, switch_from=-0.1),
                    dict(switch, switch_from=2.5), dict(switch, switch_from=3.),
                    dict(switch, switch_from=math.nan), dict(switch, typo=2),
                    dict(switch, method='shift'), dict(switch, method='truncate'),
                    dict(cutoff('shift'), method='switch')):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'lennard_jones_cutoff'):
                set_interactions(options(bad), pair())
        for patch in (dict(wca=True), dict(lennard_jones_6=False, lennard_jones_12=False),
                      dict(lennard_jones_6='false'), dict(lennard_jones_alpha=math.nan)):
            with self.assertRaises(ValueError):
                set_interactions(dict(options(switch), **patch), pair())

    def test_drivers_and_restart_protect_the_saved_potential(self):
        root = Path(__file__).resolve().parents[1]
        runner = CliRunner()
        run = runpy.run_path(str(root / 'BD.py'))['main']
        restart = runpy.run_path(str(root / 'BD-restart.py'))['main']
        nam = runpy.run_path(str(root / 'BD-NAM.py'))['main']
        with TemporaryDirectory() as tmp:
            st, cfg, xyz, enr, rst = [Path(tmp) / ('pair.' + ext)
                                      for ext in ('str', 'json', 'xyz', 'enr', 'rst')]
            st.write_text('sub A 8 9 0 0 0.75 0 2 0.25 1\nsub B 31 -8.25 0 0 1.25 0 4 1 1\n')
            settings = dict(options(cutoff('switch')), input_str_filename=str(st),
                            output_xyz_filename=str(xyz), T=298., viscosity=0.01,
                            dt=0.001, seed=13, energy_unit='kcal/mol',
                            hydrodynamics='rpy', propagation_scheme='midpoint', diff_freq=100)
            cfg.write_text(json.dumps(dict(settings, output_enr_filename=str(enr),
                                           output_rst_filename=str(rst), enr_write_freq=1,
                                           number_of_steps=8, rst_write_freq=5)))
            result = runner.invoke(run, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            expected = xyz.read_bytes(), enr.read_bytes()
            # Even with frozen RPY, each energy must use the current geometry.
            frames = xyz.read_text().splitlines()
            energies = np.loadtxt(enr, skiprows=1)[:, 1]
            self.assertEqual(len(energies), 8)
            for i, energy in enumerate(energies):
                x, y = [np.array(row.split()[1:], float) for row in frames[4*i+2:4*i+4]]
                p = y - x
                p -= 24.*np.rint(p/24.)
                self.assertAlmostEqual(energy, reference_energy(p, BOTH, 'switch'))
            for patch in (dict(lennard_jones_cutoff=cutoff('shift')),
                          dict(lennard_jones_cutoff=dict(cutoff('switch'), distance=2.6)),
                          dict(lennard_jones_alpha=2.), dict(lennard_jones_6=False)):
                cfg.write_text(json.dumps(patch))
                result = runner.invoke(restart, [str(rst), '-j', str(cfg)])
                self.assertIsInstance(result.exception, ValueError)
                self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            cfg.write_text(json.dumps({'lennard_jones_cutoff': cutoff('switch')}))
            result = runner.invoke(restart, [str(rst), '-j', str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            rule = 'capture | A+B->C | dist A B < 7 | end_simulation'
            cfg.write_text(json.dumps(dict(settings, reaction_configuration_strings=[rule])))
            result = runner.invoke(nam, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertIn("'capture': 1", result.output)


if __name__ == '__main__':
    unittest.main()
