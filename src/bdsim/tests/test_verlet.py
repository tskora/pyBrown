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

from pyBrown.bead import (Bead, build_connection_matrix, check_overlaps, reflect_sphere_step,
                          compute_pointer_immobile_pbc_matrix, compute_pointer_pbc_matrix)
from pyBrown.box import Box
from pyBrown.interactions import set_interactions
from pyBrown.neighbor_list import OverlapList, VerletList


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
        cfg = settings(hydrodynamics='rpy', check_overlaps=True)
        dense = Box(beads(), dict(cfg, verlet_skin=0.))
        sparse = Box(beads(), cfg)
        cache = sparse.interactions[0].verlet
        contacts = sparse.overlap_list
        for box in (dense, sparse):
            box.propagate(.0001)
            box.inp['reaction_configuration_strings'] = ['freeze | A+B->C | dist A B < 2.5 | freeze']
            box._initialize_reactions()
            box.propagate(.0001, False, False, False)
            self.assertEqual(box.mobile_bead_indices, [2, 3])
            self.assertGreater(box.E, 0.)  # B-C has become a fixed-mobile pair.
        self.assertIsNot(sparse.interactions[0].verlet, cache)
        self.assertIsNot(sparse.overlap_list, contacts)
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
            for original, wca in product((0., .5), (False, True)):
                cfg.write_text(json.dumps(dict(data, output_enr_filename=str(enr),
                                               output_rst_filename=str(rst), enr_write_freq=1,
                                               number_of_steps=8, rst_write_freq=5, verlet_skin=original, wca=wca)))
                result = runner.invoke(run, [str(cfg)])
                self.assertEqual(result.exit_code, 0, repr(result.exception))
                expected = xyz.read_bytes(), enr.read_bytes()
                for bad in (dict(verlet_skin=-1.), dict(verlet_skin=.7, box_length=21.),
                            dict(verlet_skin=.7, check_overlaps=False)):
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


class TestOverlapList(unittest.TestCase):

    def test_exact_contact_signed_gaps_and_mask(self):
        # The small sphere would have negative search radius if the negative
        # gap were split in half. Its zero LJ well depth is irrelevant.
        a = Bead([0., 0., 0.], .125, hard_core_radius=.02, bead_id=1)
        b = Bead([3., 0., 0.], 2., mobile=False, bead_id=2)
        pair = [a, b]
        cache = OverlapList(16., .5)
        for gap in (-.5, 0., .125):
            limit = a.a + b.a + gap
            mask = build_connection_matrix(pair)
            for x, expected in ((limit, True), (np.nextafter(limit, np.inf), False),
                                (np.nextafter(limit, 0.), True)):
                b.r[0] = x
                for candidate in (None, cache):
                    self.assertEqual(check_overlaps(pair, 16., gap, mask, candidate), expected)
            before = cache.rebuilds
            b.bonded_with.append(1)
            self.assertFalse(check_overlaps(pair, 16., gap, build_connection_matrix(pair), cache))
            b.bonded_with.clear()
            a.mobile = False
            self.assertFalse(check_overlaps(pair, 16., gap, build_connection_matrix(pair), cache))
            a.mobile = True
            self.assertEqual(cache.rebuilds, before)
        b.r[0] = 4.
        self.assertFalse(check_overlaps(pair, 16., 0., mask, cache))
        b.a = 4.
        self.assertTrue(check_overlaps(pair, 16., 0., mask, cache))

    def test_periodic_motion_and_hydrodynamic_radii(self):
        sites = [Bead([9.875, 0., 0.], 1., hard_core_radius=.01, epsilon_LJ=.2),
                 Bead([-8., 0., 0.], 1., hard_core_radius=.01, epsilon_LJ=0., mobile=False)]
        b = Box(sites, settings(check_overlaps=True))
        self.assertEqual(b.overlap_list.pair_count, 1)
        self.assertEqual(evaluate(b.interactions[0], sites[:1], sites[1:], 20.)[0], 0.)
        sites[0].r[0] = -9.9375
        self.assertTrue(b._check_overlaps())
        self.assertEqual(b.overlap_list.rebuilds, 1)
        sites[0].r[0] = -9.875
        self.assertTrue(b._check_overlaps())
        self.assertEqual(b.overlap_list.rebuilds, 2)
        with self.assertRaisesRegex(AssertionError, 'starting configuration'):
            Box(sites, settings(check_overlaps=True, wca=False))

    def test_mixed_order_many_cells_and_small_grids(self):
        rng = np.random.default_rng(1347)
        for n, length in ((0, 10.), (1, 10.), (9, 6.), (100, 25.), (287, 36.)):
            sites = [Bead(r, rng.uniform(.25, .95), mobile=i % 3 != 0, bead_id=i)
                     for i, r in enumerate(rng.uniform(-length/2, length/2, (n, 3)))]
            cache = OverlapList(length, .9)
            mask = build_connection_matrix(sites)
            for trial in range(25):
                gap = [-.1, 0., .2][trial//10]
                for b in sites:
                    b.r += rng.uniform(-.05, .05, 3)
                if n >= 2 and trial % 5 == 0:
                    sites[1].r[:] = sites[0].r + [length+.1, 0., 0.]
                expected = check_overlaps(sites, length, gap, mask)
                self.assertEqual(check_overlaps(sites, length, gap, mask, cache), expected)
                # Compare the actual candidate set at its build reference,
                # so an unrelated overlapping pair cannot mask a missing one.
                ii, jj = np.triu_indices(n, 1)
                delta = cache._reference[ii] - cache._reference[jj]
                delta -= length*np.rint(delta/length)
                keep = np.linalg.norm(delta, axis=1) <= cache._reach[ii] + cache._reach[jj] + cache.skin
                np.testing.assert_array_equal(cache._pairs, np.stack((ii[keep], jj[keep]), axis=1))

    def test_rejected_trial_predictor_and_rollback(self):
        for scheme in ('ermak', 'midpoint'):
            # Both sites start outside the list. The first draw puts the
            # predictor inside the sphere, the second fails only at the end.
            # The last draw must be checked after undoing the rejected move.
            for skin in (0., .25):
                sites = [Bead([0., 0., 0.], 1., mobile=False), Bead([-3., 0., 0.], 1.)]
                box = Box(sites, settings(wca=False, check_overlaps=True, verlet_skin=skin,
                                          propagation_scheme=scheme, m_midpoint=2))
                if skin:
                    self.assertEqual(box.overlap_list.pair_count, 0)
                draws = [np.array([x, 0., 0.]) for x in (3., 1.25, -.5)]
                with patch.object(box, '_stochastic_product', side_effect=draws), \
                        patch.object(box, '_check_overlaps', wraps=box._check_overlaps) as checks:
                    box.propagate(.5)
                self.assertEqual(checks.call_count, 3 if scheme == 'ermak' else 5)
                self.assertEqual(box.draw_count, 9)
                np.testing.assert_array_equal(box.mobile_beads[0].r, [-3.5, 0., 0.])

    def test_reflection_swept_path_and_long_segment_fallback(self):
        # Initial and final positions alone miss a pass through a sphere.
        # Cover the buffered path, a full scan, a periodic image, and bounces.
        for points, step, skin, end in (((-3., 0.), 6., 8., -7.),
                                         ((-3., 0.), 6., .3, -7.),
                                         ((-4., 4.), -15., .3, -9.),
                                         ((0., -3., 3.), 4.5, 5., .5)):
            sites = [Bead([x, 0., 0.], 1., mobile=i == 0) for i, x in enumerate(points)]
            cache = OverlapList(20., skin)
            args = (sites, [0], build_connection_matrix(sites), 20., 0.,
                    [step, 0., 0.], np.ones(3), 10)
            reference = reflect_sphere_step(*args)
            actual = reflect_sphere_step(*args, overlap_list=cache)
            np.testing.assert_array_equal(actual, reference)
            self.assertAlmostEqual(actual[0, 0], end, places=11)
            self.assertEqual(cache.fallbacks > 0, skin < 1.)

    def test_reflection_tie_order_and_changed_direction(self):
        # (0, 3) must win over (1, 2) even though (1, 2) is emitted first
        # by a lower-triangle traversal. Both contacts have the same time.
        q = np.array([[0., 0., 0.], [0., 8., 0.], [2.25, 8., 0.], [2.25, 0., 0.]])
        v = np.zeros_like(q)
        v[:2, 0] = .5
        mask = np.zeros((4, 4), dtype=np.intc)
        cache = OverlapList(24., 1.)
        hit = np.empty(6)
        self.assertTrue(cache._search(q, np.ones(4), 24., 0., mask, v, hit))
        np.testing.assert_array_equal(hit[1:3], [0., 3.])
        mask[0, 3] = mask[3, 0] = 1
        self.assertTrue(cache._search(q, np.ones(4), 24., 0., mask, v, hit))
        np.testing.assert_array_equal(hit[1:3], [1., 2.])

    def test_seeded_hard_spheres_with_contacts_and_restart(self):
        for hydro, scheme, method in product(('nohi', 'rpy'), ('ermak', 'midpoint'),
                                              ('reflect', 'resample')):
            sites = [Bead([x, 0., 0.], 1., mobile=i != 1) for i, x in enumerate([-2.03, 0., 2.03])]
            cfg = settings(wca=False, hydrodynamics=hydro, check_overlaps=True,
                           propagation_scheme=scheme, collision_method=method, overlap_treshold=.001)
            dense = Box(copy.deepcopy(sites), dict(cfg, verlet_skin=0.))
            sparse = Box(sites, cfg)
            for k in range(32):
                if k == 13:
                    sparse = pickle.loads(pickle.dumps(sparse))
                    self.assertEqual(sparse.overlap_list.rebuilds, 0)
                for box in (dense, sparse):
                    box.propagate(.003, k % 4 == 0, False, False)
                self.assertEqual(sparse.draw_count, dense.draw_count)
                np.testing.assert_array_equal([b.r for b in dense.beads], [b.r for b in sparse.beads])
            if method == 'resample':
                self.assertGreater(dense.draw_count, 32*6)
            else:
                self.assertEqual(dense.draw_count, 32*6)

    def test_hard_sphere_list_configuration(self):
        self.assertIsNone(Box(beads(), settings()).overlap_list)
        with patch('pyBrown.neighbor_list._overlaps', None):
            with self.assertRaisesRegex(RuntimeError, 'libpyBrown'):
                Box(beads(), settings(wca=False, check_overlaps=True))
            self.assertIsNone(Box(beads(), settings(check_overlaps=True, verlet_skin=0.)).overlap_list)
        b = Box(beads(), settings(wca=False, check_overlaps=True))
        self.assertEqual(b.interactions, [])
        with self.assertRaisesRegex(ValueError, 'box length'):
            check_overlaps(b.beads, 21., 0., b.connection_matrix, b.overlap_list)


if __name__ == '__main__':
    unittest.main()
