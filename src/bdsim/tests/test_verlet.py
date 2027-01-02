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


"""Compare the periodic neighbor search and complete trajectories to dense pyBrown."""

import copy
from itertools import product
import json
from pathlib import Path
import pickle
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from click.testing import CliRunner
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyBrown.bead import Bead, compute_pointer_immobile_pbc_matrix, compute_pointer_pbc_matrix
from pyBrown.box import Box
from pyBrown.interactions import set_interactions
from pyBrown.neighbor_list import VerletList


def settings(**overrides):
    data = dict(box_length=20., T=298., viscosity=0.01, seed=13, hydrodynamics='nohi',
                propagation_scheme='ermak', m_midpoint=100, immobile_labels=[],
                check_overlaps=False, overlap_treshold=0., max_move_attempts=1000,
                external_force=[0., 0., 0.], energy_unit='kcal/mol', debug=False,
                verbose=False, custom_interactions=False, wca=True,
                lennard_jones_6=False, lennard_jones_12=False, verlet_skin=0.5)
    data.update(overrides)
    return data


def lj(method='switch', unit='sigma', distance=2.5):
    spec = dict(method=method, distance=distance, unit=unit)
    if method == 'switch':
        spec['switch_from'] = 0.8*distance
    return dict(wca=False, lennard_jones_6=True, lennard_jones_12=True,
                lennard_jones_cutoff=spec)


def beads():
    return [Bead([x, 0., 0.], 0.7, name, 1., 0.3, bead_id=i+1)
            for i, (name, x) in enumerate(zip('ABCD', [9., -9., -6.9, 0.]))]


def evaluate(term, moving, fixed, length):
    # A list must be self-sufficient, with no dense inputs at all.
    rij = rik = None
    if term.verlet is None:
        rij = compute_pointer_pbc_matrix(moving, length)
        rik = compute_pointer_immobile_pbc_matrix(moving, fixed, length)
    force = np.arange(3*len(moving), dtype=float)/10.
    energy = term.compute_forces_and_energy(moving, rij, force, fixed, rik)
    return energy, force


class TestVerlet(unittest.TestCase):

    def check_equal(self, dense, sparse, moving, fixed, length):
        e, f = evaluate(dense, moving, fixed, length)
        value, actual = evaluate(sparse, moving, fixed, length)
        self.assertEqual(value, e)
        np.testing.assert_array_equal(actual, f)
        return value

    def test_enter_and_leave_cutoff_without_rebuild_across_face(self):
        a, b = beads()[:2]
        a.r[0], b.r[0] = 9.875, -8.0
        cfg = settings(**lj('truncate', 'angstrom', 2.))
        term, = set_interactions(cfg, [a, b])
        # b is a fixed site. A small motion through +L/2 enters the cutoff.
        self.assertEqual(evaluate(term, [a], [b], 20.)[0], 0.)
        self.assertEqual(term.verlet.pair_count, 1)
        a.r[0] = -9.9375
        self.assertGreater(evaluate(term, [a], [b], 20.)[0], 0.)
        a.r[0] = 9.875
        self.assertEqual(evaluate(term, [a], [b], 20.)[0], 0.)
        self.assertEqual(term.verlet.rebuilds, 1)
        a.r[0] = -9.875  # exactly half the buffer from the reference
        evaluate(term, [a], [b], 20.)
        self.assertEqual(term.verlet.rebuilds, 2)

    def test_missing_pair_and_accumulated_motion(self):
        a, b = beads()[:2]
        a.r[0], b.r[0] = 0., 2.8
        term, = set_interactions(settings(), [a, b])
        evaluate(term, [a, b], [], 20.)
        self.assertEqual(term.verlet.pair_count, 0)
        for _ in range(3):
            a.r[0] += .1
            b.r[0] -= .1
            e, _ = evaluate(term, [a, b], [], 20.)
        self.assertEqual(term.verlet.rebuilds, 2)
        self.assertGreater(e, 0.)
        self.assertEqual(term.verlet.pair_count, 1)

    def test_rebuild_on_site_or_mobility_changes(self):
        a, b = beads()[:2]
        cfg = settings()
        sparse, = set_interactions(cfg, [a, b])
        dense, = set_interactions(dict(cfg, verlet_skin=0), [a, b])
        a.epsilon_LJ = 0.
        self.assertEqual(self.check_equal(dense, sparse, [a, b], [], 20.), 0.)
        a.epsilon_LJ = 0.3
        self.assertGreater(self.check_equal(dense, sparse, [a, b], [], 20.), 0.)
        b.hard_core_radius = .2
        self.assertEqual(self.check_equal(dense, sparse, [a, b], [], 20.), 0.)
        self.check_equal(dense, sparse, [a], [b], 20.)
        self.check_equal(dense, sparse, [], [a, b], 20.)
        self.assertEqual(sparse.verlet.rebuilds, 5)

    def test_mixed_sizes_periodic_cells_and_dense_order(self):
        rng = np.random.default_rng(42)
        points = np.indices((7, 7, 7)).reshape(3, -1).T
        sites = [Bead(3.*p - 9. + rng.uniform(-0.15, 0.15, 3), 0.8,
                      hard_core_radius=rng.uniform(1., 1.9), epsilon_LJ=rng.uniform(.1, .9))
                 for p in points]
        moving, fixed = sites[60:], sites[:60]
        # Multiple 128-row blocks, mobile-fixed interactions, wraparound,
        # different per-pair cutoffs and more neighbors than initial capacity.
        cases = [{}] + [lj(m, u, 2.5 if u == 'sigma' else 6.5)
                        for m, u in product(('truncate', 'shift', 'switch'), ('angstrom', 'sigma'))]
        for opts in cases:
            cfg = settings(box_length=21., **opts)
            sparse, = set_interactions(cfg, sites)
            dense, = set_interactions(dict(cfg, verlet_skin=0.), sites)
            for size in (0., .02, .35):
                for b in sites:
                    b.r += rng.uniform(-size, size, 3)
                    b.keep_in_box(21.)
                self.check_equal(dense, sparse, moving, fixed, 21.)
            self.assertEqual(sparse.verlet.rebuilds, 2)

    def test_tiny_cell_grids_buffer_growth_and_half_box_ties(self):
        rng = np.random.default_rng(88)
        for n, length in ((1, 6.), (40, 6.), (30, 12.), (75, 120.), (10, 1.e6)):
            xyz = rng.uniform(-length, length, (n, 3))
            if n > 1:
                xyz[:3] = [[0., 0., 0.], [3., 0., 0.], [-3., 0., 0.]]
            reach = np.full(n, 2.)
            m = max(1, n-1)
            cache = VerletList(length, 1.5)
            actual = {}
            for fixed, ii, jj, vectors in cache._current_blocks(xyz, reach, m, 128):
                for i, j, p in zip(ii, jj, vectors):
                    self.assertNotIn((i, j), actual)
                    actual[i, j] = p
            sites = [Bead(r, .1) for r in xyz]
            rij = compute_pointer_pbc_matrix(sites[:m], length)
            rik = compute_pointer_immobile_pbc_matrix(sites[:m], sites[m:], length)
            expected = 0
            for i in range(m):
                for j in list(range(i)) + list(range(m, n)):
                    p = rij[i, j] if j < m else rik[i, j-m]
                    if np.linalg.norm(p) <= 5.5:
                        expected += 1
                        np.testing.assert_array_equal(actual[i, j], p)
            self.assertEqual(cache.pair_count, expected)

    def test_invalid_settings_and_legacy_library(self):
        for skin in (-1., True, '0.5', np.inf, np.nan, None):
            with self.assertRaisesRegex(ValueError, 'verlet_skin'):
                set_interactions(settings(verlet_skin=skin), beads())
        for cfg in (settings(wca=False), settings(wca=False, lennard_jones_6=True,
                                                  lennard_jones_alpha=4.)):
            with self.assertRaisesRegex(ValueError, 'verlet_skin'):
                set_interactions(cfg, beads())
        with patch('pyBrown.neighbor_list._build', None):
            with self.assertRaisesRegex(RuntimeError, 'libpyBrown'):
                set_interactions(settings(), beads())
            self.assertIsNone(set_interactions(settings(verlet_skin=0), beads())[0].verlet)

    def assert_same_step(self, reference, actual):
        self.assertEqual(reference.E, actual.E)
        self.assertEqual(reference.draw_count, actual.draw_count)
        np.testing.assert_array_equal(reference.F, actual.F)
        np.testing.assert_array_equal([b.r for b in reference.beads], [b.r for b in actual.beads])

    def test_seeded_trajectories_and_checkpoint(self):
        for hydro, scheme, collision in product(('nohi', 'rpy', 'rpy_lub', 'rpy_beenakker'),
                                                 ('ermak', 'midpoint'), ('resample', 'reflect')):
            with self.subTest(hydro=hydro, scheme=scheme, collision=collision):
                cfg = settings(hydrodynamics=hydro, propagation_scheme=scheme, check_overlaps=True,
                               collision_method=collision, lubrication_cutoff=1., cichocki_correction=True)
                dense = Box(beads(), dict(cfg, verlet_skin=0.))
                sparse = Box(beads(), cfg)
                for step in range(9):
                    if step == 4:
                        sparse = pickle.loads(pickle.dumps(sparse))
                        cache = sparse.interactions[0].verlet
                        self.assertEqual((cache.rebuilds, cache.pair_count), (0, 0))
                    for box in (dense, sparse):
                        box.propagate(.0001, step % 5 == 0, step % 3 == 0, False)
                    self.assert_same_step(dense, sparse)
                self.assertEqual(cache.rebuilds, 1)

    def test_skip_only_unused_dense_matrices(self):
        for hydro in ('nohi', 'rpy'):
            box = Box(beads(), settings(hydrodynamics=hydro, immobile_labels=['B']))
            with patch.object(box, '_compute_rij_matrix', wraps=box._compute_rij_matrix) as rij, \
                    patch.object(box, '_compute_rik_matrix', wraps=box._compute_rik_matrix) as rik:
                box.propagate(.0001)
                box.propagate(.0001, False, False, False)
                self.assertEqual(rij.call_count, int(hydro == 'rpy'))
                rik.assert_not_called()
                self.assertGreater(box.E, 0.)
        sites = beads()
        sites[0].bonded_with.append(2)
        sites[0].bonded_how[2] = [2.4, 1.]
        cfg = settings(immobile_labels=['B'], **lj())
        dense = Box(copy.deepcopy(sites), dict(cfg, verlet_skin=0.))
        sparse = Box(sites, cfg)
        for _ in range(3):
            for box in (dense, sparse):
                box.propagate(.0001)
            self.assert_same_step(dense, sparse)
            self.assertEqual(sparse.rik.shape, (3, 1, 3))

    def test_freeze_changes_list_and_hydrodynamic_rows(self):
        cfg = settings(hydrodynamics='rpy')
        dense = Box(beads(), dict(cfg, verlet_skin=0.))
        sparse = Box(beads(), cfg)
        cache = sparse.interactions[0].verlet
        for box in (dense, sparse):
            box.propagate(.0001)
            box.inp['reaction_configuration_strings'] = ['freeze | A+B->C | dist A B < 2.5 | freeze']
            box._initialize_reactions()
            box.propagate(.0001, False, False, False)
            self.assertEqual(box.mobile_bead_indices, [2, 3])
            self.assertGreater(box.E, 0.)  # B-C has become a fixed-mobile pair.
        self.assertIsNot(sparse.interactions[0].verlet, cache)
        self.assert_same_step(dense, sparse)
        np.testing.assert_array_equal(dense.D, sparse.D)

    def test_drivers_and_changing_skin_on_restart(self):
        root = Path(__file__).resolve().parents[1]
        runner = CliRunner()
        run, restart, nam = [runpy.run_path(str(root / script))['main']
                             for script in ('BD.py', 'BD-restart.py', 'BD-NAM.py')]
        with TemporaryDirectory() as tmp:
            st, cfg, xyz, enr, rst = [Path(tmp) / ('pair.' + ext)
                                      for ext in ('str', 'json', 'xyz', 'enr', 'rst')]
            st.write_text('sub A 8 8.5 0 0 0.75 0 2 0.25 1\nsub B 31 -8.5 0 0 1.25 0 4 1 1\n')
            data = dict(input_str_filename=str(st), output_xyz_filename=str(xyz),
                        box_length=20., T=298., viscosity=0.01, dt=0.001, seed=13,
                        wca=True, energy_unit='kcal/mol', verlet_skin=.5)
            for original in (0., .5):
                cfg.write_text(json.dumps(dict(data, output_enr_filename=str(enr),
                                               output_rst_filename=str(rst), enr_write_freq=1,
                                               number_of_steps=8, rst_write_freq=5, verlet_skin=original)))
                result = runner.invoke(run, [str(cfg)])
                self.assertEqual(result.exit_code, 0, repr(result.exception))
                expected = xyz.read_bytes(), enr.read_bytes()
                for bad in (dict(verlet_skin=-1.), dict(verlet_skin=.7, box_length=21.)):
                    cfg.write_text(json.dumps(bad))
                    result = runner.invoke(restart, [str(rst), '-j', str(cfg)])
                    self.assertIsInstance(result.exception, ValueError)
                    self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
                for skin in (0., .25, 1.):
                    cfg.write_text(json.dumps(dict(verlet_skin=skin)))
                    result = runner.invoke(restart, [str(rst), '-j', str(cfg)])
                    self.assertEqual(result.exit_code, 0, repr(result.exception))
                    self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            rule = 'capture | A+B->C | dist A B < 4 | end_simulation'
            cfg.write_text(json.dumps(dict(data, reaction_configuration_strings=[rule])))
            result = runner.invoke(nam, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertIn("'capture': 1", result.output)


if __name__ == '__main__':
    unittest.main()
