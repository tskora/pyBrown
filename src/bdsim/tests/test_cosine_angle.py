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


"""Unit, topology and integration tests for the BD_BOX cosine angle."""

import math
from pathlib import Path
import pickle
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyBrown.bead import (compute_pointer_pbc_matrix,
                          compute_pointer_immobile_pbc_matrix)
from pyBrown.box import Box
from pyBrown.input import read_str_file
from pyBrown.interactions import (Interactions, cosine_angle_force, cosine_angle_energy,
                                  harmonic_angle_force, harmonic_angle_energy,
                                  kcal_per_mole_to_joule, set_interactions)


IDS = (27, 8, 41)
XYZ = np.array([[2., 0., 0.], [0., 0., 0.], [0., 3., 0.]])
OPTIONS = dict(box_length=10., lennard_jones_6=False, lennard_jones_12=False,
               custom_interactions=False)


def read(records='angle cos 27 8 41 60 4', xyz=XYZ):
    sites = ''.join(f'sub B {i} {x} {y} {z} 0.25 0 0.5 0 1\n'
                    for i, (x, y, z) in zip(IDS, xyz))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'bend.str'
        path.write_text(sites + records + '\n')
        return read_str_file(path)


def evaluate(beads, interactions=None):
    mobile = [b for b in beads if b.mobile]
    fixed = [b for b in beads if not b.mobile]
    rij = compute_pointer_pbc_matrix(mobile, 10.)
    rik = compute_pointer_immobile_pbc_matrix(mobile, fixed, 10.)
    if interactions is None:
        interactions = set_interactions(OPTIONS, beads)
    initial = np.arange(3 * len(mobile), dtype=float)
    force = initial.copy()
    energy = sum(term.compute_forces_and_energy(mobile, rij, force, fixed, rik)
                 for term in interactions)
    return energy, (force - initial).reshape(-1, 3)


class TestCosineAngle(unittest.TestCase):

    def test_str_uses_degrees_and_cosine_difference(self):
        energy, force = evaluate(read())
        self.assertAlmostEqual(energy, 0.5)
        np.testing.assert_allclose(force, [[0., 1., 0.], [-2/3, -1., 0.], [2/3, 0., 0.]])
        energy, force = evaluate(read('angle cos 27 8 41 90 4'))
        self.assertEqual(energy, 0.)
        np.testing.assert_array_equal(force, np.zeros((3, 3)))

    def test_same_triplet_mixed_terms_and_input_order(self):
        harmonic = 'angle angle 27 8 41 120 3'
        cosine = 'angle cos 27 8 41 60 4'
        second = 'angle cos 27 8 41 120 5'
        eh, fh = evaluate(read(harmonic))
        self.assertAlmostEqual(eh, 1.5 * (math.pi / 6)**2)
        ec, fc = evaluate(read(cosine))
        es, fs = evaluate(read(second))
        for records in ((harmonic, cosine, second), (second, cosine, harmonic)):
            e, f = evaluate(read('\n'.join(records)))
            self.assertAlmostEqual(e, eh + ec + es)
            np.testing.assert_allclose(f, fh + fc + fs, atol=1e-14)

    def test_forces_against_independent_gradient(self):
        rng = np.random.default_rng(108)
        beads = read('angle cos 27 8 41 113 2.7')
        for _ in range(24):
            xyz = rng.normal(size=(3, 3))

            def reference(x):
                a, b = x[0] - x[1], x[2] - x[1]
                theta = math.atan2(np.linalg.norm(np.cross(a, b)), a @ b)
                return 1.35 * (math.cos(theta) - math.cos(math.radians(113.)))**2

            args = (*beads, *np.diff(xyz, axis=0))
            self.assertAlmostEqual(cosine_angle_energy(*args), reference(xyz))
            force = cosine_angle_force(*args).reshape(3, 3)
            h = 1e-6
            steps = h * np.eye(9).reshape(9, 3, 3)
            fd = [(reference(xyz-d) - reference(xyz+d)) / (2*h) for d in steps]
            np.testing.assert_allclose(force.ravel(), fd, rtol=2e-7, atol=3e-9)
            np.testing.assert_allclose(force.sum(axis=0), 0., atol=1e-13)
            np.testing.assert_allclose(np.cross(xyz, force).sum(axis=0), 0., atol=1e-13)
            self.assertAlmostEqual(force[0] @ (xyz[0]-xyz[1]), 0.)
            self.assertAlmostEqual(force[2] @ (xyz[2]-xyz[1]), 0.)

    def test_collinear_and_almost_collinear(self):
        for target, sign in ((0, 1.), (180, -1.)):
            xyz = np.array([[2., 0., 0.], [0., 0., 0.], [sign, 0., 0.]])
            with np.errstate(all='raise'):
                e, f = evaluate(read('angle cos 27 8 41 90 3', xyz))
                self.assertAlmostEqual(e, 1.5)
                np.testing.assert_array_equal(f, np.zeros((3, 3)))
                beads = read(f'angle cos 27 8 41 {target} 3', xyz)
                self.assertEqual(evaluate(beads)[0], 0.)
                # At this scale cos(theta) rounds to +/-1. Check the
                # quartic energy and cubic force without an absolute tolerance.
                xyz[2, 1] = 1e-8
                args = (*beads, *np.diff(xyz, axis=0))
                np.testing.assert_allclose(cosine_angle_energy(*args), 3.75e-33,
                                           rtol=1e-12, atol=0.)
                np.testing.assert_allclose(cosine_angle_force(*args)[7], -1.5e-24,
                                           rtol=1e-12, atol=0.)

    def test_zero_length_is_undefined(self):
        for endpoint in (0, 2):
            xyz = XYZ.copy()
            xyz[endpoint] = xyz[1]
            with self.assertRaisesRegex(ValueError, 'zero-length'):
                evaluate(read(xyz=xyz))

    def test_mixed_mobility_pbc_reordering_and_fixed_bond(self):
        xyz = np.array([[1.9, 4.2, -4.2], [5.4, 5.45, -4.0], [7.9, 3.75, -4.1]])
        # The 1-3 distance along x exceeds half the box. A fixed-fixed
        # vector inferred from the remaining bead would be in the wrong image.
        for kind, energy, force in [('cos', cosine_angle_energy, cosine_angle_force),
                                    ('angle', harmonic_angle_energy, harmonic_angle_force)]:
            beads = read(f'angle {kind} 27 8 41 80 2', (xyz+5.) % 10. - 5.)
            args = (*beads, *np.diff(xyz, axis=0), 10.)
            ref_e, ref_f = energy(*args), force(*args).reshape(3, 3)
            order = [2, 0, 1]
            for mask in range(8):
                with self.subTest(kind=kind, mask=mask):
                    for i, bead in enumerate(beads):
                        bead.mobile = bool(mask & (1 << i))
                    mobile = [i for i in order if beads[i].mobile]
                    e, f = evaluate([beads[i] for i in order])
                    self.assertAlmostEqual(e, ref_e if mobile else 0.)
                    np.testing.assert_allclose(f, ref_f[mobile], atol=1e-13)

    def test_custom_angle_visits_shared_triplet_once(self):
        custom = Interactions(lambda *args: np.arange(9.), lambda *args: 1.5,
                              bonded=True, how_many_body=3, box_length=10.)
        for extra in ('', '\nangle angle 27 8 41 120 3'):
            beads = read('angle cos 27 8 41 60 4' + extra)
            e, f = evaluate(beads, [custom])
            self.assertEqual(e, 1.5)
            np.testing.assert_array_equal(f.ravel(), np.arange(9.))

    def test_invalid_records(self):
        for record in ('angle', 'angle xyz 27 8 41 60 2', 'angle cos 27 8 41 70',
                       'angle cos 27 8 99 60 2', 'angle cos 27 8 27 60 2',
                       'angle cos 27 8 41 181 2', 'angle cos 27 8 41 nan 2',
                       'angle cos 27 8 41 70 inf'):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, 'bend.str:4:'):
                read(record)

    def test_checkpoint_and_force_units(self):
        settings = dict(OPTIONS, T=298., viscosity=0.01, seed=13, hydrodynamics='rpy',
                        propagation_scheme='midpoint', m_midpoint=100, immobile_labels=[],
                        check_overlaps=True, overlap_treshold=0., max_move_attempts=1000,
                        external_force=[0., 0., 0.], energy_unit='kcal/mol',
                        debug=False, verbose=False)
        box = Box(read(), settings)
        box.propagate(1e-5)
        self.assertAlmostEqual(box.E, 0.5)
        self.assertAlmostEqual(box.F[1] / kcal_per_mole_to_joule(1.), 1.)
        resumed = pickle.loads(pickle.dumps(box))
        for _ in range(3):
            box.propagate(1e-5)
            resumed.propagate(1e-5)
            self.assertEqual(box.E, resumed.E)
            np.testing.assert_array_equal([b.r for b in box.beads], [b.r for b in resumed.beads])

    def test_old_checkpoint_stays_harmonic(self):
        beads = read('angle angle 27 8 41 60 4')
        for bead in beads:
            del bead.cosine_angles
        restored = pickle.loads(pickle.dumps(beads))
        self.assertAlmostEqual(evaluate(restored)[0], 2*(math.pi/6)**2)
        self.assertTrue(all(not bead.cosine_angles for bead in restored))


if __name__ == '__main__':
    unittest.main()
