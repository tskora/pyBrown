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


"""Analytic, finite-difference and end-to-end checks for bonded torsions."""

import math
import pickle
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyBrown.bead import (Bead, compute_pointer_pbc_matrix,
                          compute_pointer_immobile_pbc_matrix, dihedral_pbc)
from pyBrown.box import Box
from pyBrown.input import read_str_file
from pyBrown.interactions import (dihedral_energy, dihedral_force,
                                  kcal_per_mole_to_joule, set_interactions)


IDS = (40, 7, 91, 13)
SETTINGS = dict(box_length=10., lennard_jones_6=False, lennard_jones_12=False,
                custom_interactions=False)
TERMS = """dihe cos 40 7 91 13 0.6 3 -1
dihe periodic 40 7 91 13 1.2 2 37
dihe angle 40 7 91 13 -135 0.7"""


def geometry(degrees):
    """Known signed angle with nonzero projections along the central bond."""
    phi = math.radians(degrees)
    return np.array([[-0.7, 1.3, 0.], [0., 0., 0.], [1.9, 0., 0.],
                     [2.3, 1.1 * math.cos(phi), 1.1 * math.sin(phi)]])


def evaluate(interaction, beads):
    mobile = [b for b in beads if b.mobile]
    fixed = [b for b in beads if not b.mobile]
    rij = compute_pointer_pbc_matrix(mobile, 10.)
    rik = compute_pointer_immobile_pbc_matrix(mobile, fixed, 10.)
    force = np.arange(3 * len(mobile), dtype=float)
    initial = force.copy()
    energy = interaction.compute_forces_and_energy(mobile, rij, force, fixed, rik)
    return energy, (force - initial).reshape(-1, 3)


class TestDihedrals(unittest.TestCase):

    def read(self, terms=TERMS, xyz=None):
        if xyz is None:
            xyz = geometry(62.)
        sites = ''.join(f'sub B {i} {x} {y} {z} 0.25 0 0.5 0 1\n'
                        for i, (x, y, z) in zip(IDS, xyz))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'chain.str'
            path.write_text(sites + terms + '\n')
            return read_str_file(path)

    def test_signed_cis_trans_and_reversal(self):
        for angle in (0., 35., -35., 90., -90., 179.99, -179.99, 180.):
            for positions in (geometry(angle), geometry(angle)[::-1]):
                value = dihedral_pbc(*np.diff(positions, axis=0))
                self.assertAlmostEqual(math.remainder(value-angle, 360.), 0.)

    def test_harmonic_wrap_at_trans(self):
        for actual, target in ((179., -179.), (-179., 179.), (180., 180.)):
            xyz = geometry(actual)
            beads = self.read(f'dihe angle 40 7 91 13 {target} 4', xyz)
            delta = math.radians(math.remainder(actual-target, 360.))
            args = (*beads, *np.diff(xyz, axis=0))
            self.assertAlmostEqual(dihedral_energy(*args), 2 * delta**2)
            self.assertAlmostEqual(dihedral_force(*args)[2], 4 * delta / 1.3)

    def test_cos_is_a_sign_and_periodic_is_a_phase_in_degrees(self):
        for phase, sign in ((0, '+1'), (180, '-1.0')):
            ref = self.read(f'dihe periodic 40 7 91 13 2 3 {phase}')
            old = self.read(f'dihe cos 40 7 91 13 2 3 {sign}')
            vectors = np.diff(geometry(62.), axis=0)
            expected = 2 * (1 + float(sign) * math.cos(math.radians(3 * 62)))
            self.assertAlmostEqual(dihedral_energy(*old, *vectors), expected)
            np.testing.assert_allclose(dihedral_force(*ref, *vectors),
                                       dihedral_force(*old, *vectors))

    def test_multiple_terms_add_once_per_record(self):
        beads = self.read()
        interaction, = set_interactions(SETTINGS, beads)
        energy, force = evaluate(interaction, beads)
        phi = math.radians(62.)
        expected = (0.6 * (1 - math.cos(3 * phi))
                    + 1.2 * (1 + math.cos(2 * phi - math.radians(37)))
                    + 0.35 * math.radians(-163)**2)
        self.assertAlmostEqual(energy, expected)
        parts = [self.read(line) for line in TERMS.splitlines()]
        np.testing.assert_allclose(force, sum(evaluate(interaction, b)[1] for b in parts))
        twice = self.read(TERMS + '\n' + TERMS)
        self.assertAlmostEqual(evaluate(interaction, twice)[0], 2 * energy)
        np.testing.assert_allclose(evaluate(interaction, twice)[1], 2 * force)

    def test_negative_energy_gradient_force_and_torque(self):
        rng = np.random.default_rng(591)
        for record in [*TERMS.splitlines(), TERMS]:
            beads = self.read(record)
            for _ in range(6):
                xyz = rng.normal(size=(4, 3))
                args = (*beads, *np.diff(xyz, axis=0))
                force = dihedral_force(*args).reshape(4, 3)

                def energy(x):
                    return dihedral_energy(*beads, *np.diff(x, axis=0))

                h = 1.e-6
                steps = h * np.eye(12).reshape(12, 4, 3)
                fd = [(energy(xyz - step) - energy(xyz + step)) / (2*h) for step in steps]
                np.testing.assert_allclose(force.ravel(), fd, rtol=2.e-7, atol=1.e-8)
                np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-12)
                np.testing.assert_allclose(np.cross(xyz, force).sum(axis=0), 0., atol=1.e-12)

    def test_pbc_all_mobility_patterns_and_reordered_ids(self):
        # The endpoints span more than half the box. Several fixed-fixed
        # bonds would be wrong if inferred from two mobile-fixed vectors.
        xyz = np.array([[1.9, 4.2, -4.2], [5.4, 5.45, -4.0],
                        [7.9, 3.75, -4.1], [10.6, 5.95, -5.9]])
        beads = self.read(xyz=(xyz+5.) % 10. - 5.)
        args = (*beads, *np.diff(xyz, axis=0))
        expected_energy = dihedral_energy(*args)
        expected_force = dihedral_force(*args).reshape(4, 3)
        interaction, = set_interactions(SETTINGS, beads)
        order = [2, 0, 3, 1]
        for mask in range(16):
            with self.subTest(mask=mask):
                for i, bead in enumerate(beads):
                    bead.mobile = bool(mask & (1 << i))
                mobile = [i for i in order if beads[i].mobile]
                energy, force = evaluate(interaction, [beads[i] for i in order])
                self.assertAlmostEqual(energy, expected_energy if mobile else 0.)
                np.testing.assert_allclose(force, expected_force[mobile], atol=1.e-13)

    def test_overlapping_quartets_and_bonds(self):
        beads = self.read('bond 40 7 1.0 0 2\n' + TERMS)
        extra = Bead([2.7, 0.1, 1.4], 0.25, bead_id=21)
        beads.append(extra)
        beads[1].add_dihedral(91, 13, 21, 2., 90., multiplicity=1)
        interactions = set_interactions(SETTINGS, beads)
        self.assertEqual([it.how_many_body for it in interactions], [2, 4])
        expected = np.zeros((5, 3))
        expected_energy = 0.
        for start in [0, 1]:
            quartet = beads[start:start+4]
            vectors = np.diff([b.r for b in quartet], axis=0)
            expected[start:start+4] += dihedral_force(*quartet, *vectors).reshape(4, 3)
            expected_energy += dihedral_energy(*quartet, *vectors)
        energy, force = evaluate(interactions[1], beads)
        self.assertAlmostEqual(energy, expected_energy)
        np.testing.assert_allclose(force, expected, atol=1.e-13)

    def test_custom_quartet_uses_three_ordered_vectors_once(self):
        module = types.ModuleType('test_torsion_callbacks')
        calls = []

        def torsion(b1, b2, b3, b4, r12, r23, r34, k):
            calls.append([b.bead_id for b in (b1, b2, b3, b4)])
            np.testing.assert_allclose([r12, r23, r34], np.diff(geometry(62.), axis=0))
            return k * np.arange(12.)

        module.my_bonded_4B_force = torsion
        module.my_bonded_4B_energy = lambda *args, k: k
        settings = dict(SETTINGS, custom_interactions=True,
                        custom_interactions_filename='test_torsion_callbacks.py',
                        auxiliary_custom_interactions_keywords={'k': 3.})
        beads = self.read()
        beads[1].mobile = beads[2].mobile = False
        with patch.dict(sys.modules, {module.__name__: module}):
            builtin, custom = set_interactions(settings, beads)
        energy, force = evaluate(custom, beads)
        self.assertEqual(calls, [list(IDS)])
        self.assertEqual(energy, 3.)
        np.testing.assert_array_equal(force, [[0., 3., 6.], [27., 30., 33.]])

    def test_invalid_records_report_file_and_line(self):
        for record in ('dihe', 'dihe bad 40 7 91 13 0 1',
                       'dihe cos 40 7 91 13 1 4', 'dihe cos 40 7 91 13 1 4 0',
                       'dihe periodic 40 7 91 13 1 0 0', 'dihe periodic 40 7 91 13 1 1.5 0',
                       'dihe angle 40 7 91 40 0 1', 'dihe angle 40 7 91 42 0 1',
                       'dihe angle 40 7 91 13 inf 1', 'dihe angle 40 7 91 13 0 nan'):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, 'chain.str:5:'):
                self.read(record)
        with self.assertRaisesRegex(ValueError, 'unique bead IDs'):
            self.read('sub B 40 0 0 0 0.25 0 0.5 0 1\n' + TERMS)

    def test_degenerate_geometry_is_explicit(self):
        beads = self.read()
        for index in range(3):
            v = np.eye(3)
            v[index] = 0.
            with self.assertRaisesRegex(ValueError, 'Undefined dihedral'):
                dihedral_energy(*beads, *v)
        for index in (0, 2):
            v = np.eye(3)
            v[index] = -v[1]
            with self.assertRaisesRegex(ValueError, 'collinear'):
                dihedral_force(*beads, *v)

    def test_restart_and_propagation_with_and_without_hi(self):
        for hi, scheme in [('nohi', 'ermak'), ('rpy', 'midpoint')]:
            settings = dict(SETTINGS, T=298., viscosity=0.01, seed=17, hydrodynamics=hi,
                            propagation_scheme=scheme, m_midpoint=100, immobile_labels=[],
                            check_overlaps=True, overlap_treshold=0., max_move_attempts=1000,
                            external_force=[0., 0., 0.], energy_unit='kcal/mol',
                            debug=False, verbose=False)
            box = Box(self.read(), settings)
            args = (*box.beads, *np.diff(geometry(62.), axis=0))
            expected = kcal_per_mole_to_joule(dihedral_force(*args))
            box.propagate(1.e-6)
            self.assertAlmostEqual(box.E, dihedral_energy(*args))
            np.testing.assert_allclose(box.F, expected, atol=0., rtol=1.e-12)
            resumed = pickle.loads(pickle.dumps(box))
            for _ in range(3):
                box.propagate(1.e-6)
                resumed.propagate(1.e-6)
                self.assertEqual(box.E, resumed.E)
                np.testing.assert_array_equal([b.r for b in box.beads],
                                              [b.r for b in resumed.beads])

    def test_legacy_beads_load_without_torsions(self):
        beads = self.read('')
        for bead in beads:
            del bead.dihedrals
        restored = pickle.loads(pickle.dumps(beads))
        self.assertEqual(set_interactions(SETTINGS, restored), [])
        self.assertTrue(all(b.dihedrals == {} for b in restored))


if __name__ == '__main__':
    unittest.main()
