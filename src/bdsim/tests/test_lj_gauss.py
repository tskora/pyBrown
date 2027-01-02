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

"""Lennard-Jones plus a positive Gaussian beyond the attractive well."""

import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

from click.testing import CliRunner
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyBrown.bead import Bead, compute_pointer_immobile_pbc_matrix, compute_pointer_pbc_matrix
from pyBrown.input import lj_gauss_options, normalize_simulation_options
from pyBrown.interactions import (LJ_6_12_energy, LJ_6_12_force, LJ_gauss_energy,
                                  LJ_gauss_force, set_interactions)


BUMP = dict(height=1., center=1.6, width=.2)
SALR = dict(BUMP, cutoff=dict(method="switch", unit="sigma", switch_from=1.8, distance=2.))


def pair():
    # sigma = 3 Å and epsilon = 0.5. Contact radii are different.
    return (Bead([0., 0., 0.], .75, "A", 1., .25, bead_id=8),
            Bead([4.8, 0., 0.], 1.25, "B", 2., 1., bead_id=31))


def settings(spec, skin=0.):
    return dict(lj_gauss=spec, box_length=30., custom_interactions=False,
                lennard_jones_6=False, lennard_jones_12=False, verlet_skin=skin)


def reference(r, spec, alpha=4., sigma=3., eps=.5):
    """Independent scalar energy with the expanded switching polynomial."""
    def raw(radius):
        x = radius / sigma
        g = spec["height"] * math.exp(-(x-spec["center"])**2/(2.*spec["width"]**2))
        return eps*(alpha*(x**-12-x**-6)+g)

    if "cutoff" not in spec:
        return raw(r)
    cut = spec["cutoff"]
    scale = sigma if cut["unit"] == "sigma" else 1.
    rc = scale*cut["distance"]
    if r >= rc:
        return 0.
    if cut["method"] == "shift":
        return raw(r)-raw(rc)
    if cut["method"] == "switch":
        start = scale*cut["switch_from"]
        t = max(0., (r-start)/(rc-start))
        return raw(r)*(1.-10*t**3+15*t**4-6*t**5)
    return raw(r)


class TestLJGauss(unittest.TestCase):

    def test_gaussian_at_center_and_one_standard_deviation(self):
        a, b = pair()
        for z in (-1., 0., 1.):
            p = np.array([3.*(1.6+z*.2), 0., 0.])
            for alpha in (4., 1.3):
                added = LJ_gauss_energy(a, b, p, BUMP, alpha)-LJ_6_12_energy(a, b, p, alpha)
                df = LJ_gauss_force(a, b, p, BUMP, alpha)-LJ_6_12_force(a, b, p, alpha)
                self.assertAlmostEqual(added, .5*math.exp(-z*z/2.))
                np.testing.assert_allclose(df, [-z*added/.6, 0., 0.], atol=2.e-15)

    def test_salr_profile_and_tail(self):
        a, b = pair()
        def u(x):
            return LJ_gauss_energy(a, b, [3.*x, 0., 0.], SALR)/.5
        def force(x):
            return LJ_gauss_force(a, b, [3.*x, 0., 0.], SALR)[0]
        well = brentq(force, 1., 1.3)
        peak = brentq(force, 1.4, 1.8)
        self.assertAlmostEqual(well, 1.1125054831840147)
        self.assertAlmostEqual(u(well), -.9457137818100003)
        self.assertAlmostEqual(peak, 1.6285037714048962)
        self.assertAlmostEqual(u(peak), .7869421986885229)
        self.assertLess(force(1.), 0.)
        self.assertGreater(force(1.3), 0.)
        for x in np.linspace(peak+1.e-5, 2.-1.e-5, 101):
            self.assertGreater(u(x), 0.)
            self.assertLess(force(x), 0.)
        self.assertEqual(u(2.), 0.)
        self.assertEqual(force(2.), 0.)
        self.assertEqual(u(3.), 0.)
        self.assertLess(LJ_gauss_energy(a, b, [9., 0., 0.], BUMP), 0.)

    def test_force_against_cartesian_energy_differences(self):
        a, b = pair()
        for unit in ("sigma", "angstrom"):
            for method in (None, "truncate", "shift", "switch"):
                model = dict(BUMP, height=1.3, center=1.57, width=.23)
                if method:
                    factor = 3. if unit == "angstrom" else 1.
                    model["cutoff"] = dict(unit=unit, distance=2.*factor, method=method)
                    if method == "switch":
                        model["cutoff"]["switch_from"] = 1.8*factor
                for r in (2.9, 3.5, 4.7, 5.2, 5.7, 5.92, 6.1):
                    with self.subTest(model=model, r=r):
                        p = np.array([2., -6., 3.])*r/7.
                        def u(q):
                            return reference(np.linalg.norm(q), model, alpha=3.1)
                        self.assertAlmostEqual(LJ_gauss_energy(a, b, p, model, 3.1), u(p), places=13)
                        step = 1.e-4
                        # Moving bead 1 by +delta reduces the supplied pointer.
                        grad = [(u(p-2*e)-8*u(p-e)+8*u(p+e)-u(p+2*e))/(12.*step)
                                for e in step*np.eye(3)]
                        f = LJ_gauss_force(a, b, p, model, 3.1)
                        np.testing.assert_allclose(f, grad, rtol=2.e-8, atol=2.e-10)
                        np.testing.assert_array_equal(f, -LJ_gauss_force(b, a, -p, model, 3.1))

    def test_zero_gaussian_recovers_lj_and_shift_leaves_force(self):
        a, b = pair()
        for method in (None, "truncate", "shift", "switch"):
            model = dict(BUMP, height=0.)
            if method:
                model["cutoff"] = dict(method=method, distance=2., unit="sigma")
                if method == "switch":
                    model["cutoff"]["switch_from"] = 1.8
            for r in (3., 5.7, 6., 7.):
                p = np.array([r, 0., 0.])
                cut = model.get("cutoff")
                self.assertAlmostEqual(LJ_gauss_energy(a, b, p, model),
                                       LJ_6_12_energy(a, b, p, 4., cut))
                np.testing.assert_allclose(LJ_gauss_force(a, b, p, model),
                                           LJ_6_12_force(a, b, p, 4., cut), atol=1.e-14)
                if method == "shift" and r < 6.:
                    shifted = dict(BUMP, cutoff=cut)
                    np.testing.assert_array_equal(LJ_gauss_force(a, b, p, shifted),
                                                  LJ_gauss_force(a, b, p, BUMP))

    def test_disabled_sites_coincidence_and_narrow_tail(self):
        a, b = pair()
        with self.assertRaisesRegex(ValueError, "coincident"):
            LJ_gauss_energy(a, b, np.zeros(3), BUMP)
        with self.assertRaisesRegex(ValueError, "finite"):
            LJ_gauss_force(a, b, [np.nan, 0., 0.], SALR)
        p = np.array([3., 0., 0.])
        with np.errstate(all="raise"):
            np.testing.assert_allclose(LJ_gauss_force(a, b, p, dict(BUMP, width=1.e-310)),
                                       LJ_6_12_force(a, b, p, 4.))
        a.epsilon_LJ = 0.
        self.assertEqual(LJ_gauss_energy(a, b, np.zeros(3), BUMP), 0.)
        np.testing.assert_array_equal(LJ_gauss_force(a, b, p, SALR), 0.)
        a.epsilon_LJ = -1.
        with self.assertRaisesRegex(ValueError, "epsilon_LJ"):
            set_interactions(settings(BUMP), [a, b])

    def test_periodic_mixed_sites_and_fixed_partners(self):
        a, b = pair()
        a.r[0], b.r[0] = 13., -12.7
        c = Bead([8., 1., 0.], 1., "C", 2.2, 2.)
        fixed = [Bead([-12., 5.5, 0.], 1., "D", 1.5, 1.4, mobile=False),
                 Bead([14., -4., 0.], 1., "E", 1.7, .8, mobile=False)]
        moving = [a, b, c]
        sites = moving+fixed
        rij = compute_pointer_pbc_matrix(moving, 30.)
        rik = compute_pointer_immobile_pbc_matrix(moving, fixed, 30.)
        for model in (BUMP, SALR, dict(BUMP, cutoff=dict(method="shift", unit="angstrom", distance=6.)),
                      dict(BUMP, cutoff=dict(method="truncate", unit="sigma", distance=2.))):
            expected = 0.
            forces = np.ones((3, 3))
            for i, first in enumerate(moving):
                for j in range(i+1, len(sites)):
                    second = sites[j]
                    p = second.r-first.r
                    p -= 30.*np.rint(p/30.)
                    sigma = first.hard_core_radius + second.hard_core_radius
                    eps = math.sqrt(first.epsilon_LJ*second.epsilon_LJ)
                    expected += reference(np.linalg.norm(p), model, sigma=sigma, eps=eps)
                    f = LJ_gauss_force(first, second, p, model)
                    forces[i] += f
                    if second.mobile:
                        forces[j] -= f
            for skin in ((0., .8) if "cutoff" in model else (0.,)):
                term, = set_interactions(settings(model, skin), sites)
                f = np.ones(9)
                u = term.compute_forces_and_energy(moving, None if skin else rij, f,
                                                    fixed, None if skin else rik)
                self.assertAlmostEqual(u, expected, places=12)
                np.testing.assert_allclose(f.reshape(-1, 3), forces, atol=1.e-13)
                if skin:
                    self.assertEqual(u, dense_energy)
                    np.testing.assert_array_equal(f, dense)
                else:
                    dense, dense_energy = f, u

    def test_verlet_crossing_within_skin(self):
        a, b = pair()
        term, = set_interactions(settings(SALR, 1.), [a, b])
        for r in (6.2, 5.8, 6., 6.1):
            b.r[0] = r
            f = np.zeros(6)
            u = term.compute_forces_and_energy([a, b], None, f)
            self.assertAlmostEqual(u, reference(r, SALR))
            np.testing.assert_array_equal(f[:3], -f[3:])
            self.assertEqual(term.verlet.rebuilds, 1)
        with self.assertRaisesRegex(ValueError, "verlet_skin"):
            set_interactions(settings(BUMP, 1.), [a, b])
        term, = set_interactions(dict(settings(BUMP, 1.), check_overlaps=True), [a, b])
        self.assertIsNone(term.verlet)

    def test_invalid_inputs_and_conflicts(self):
        for bad in (None, {}, True, "yes", dict(BUMP, typo=1.), dict(BUMP, height=-1.),
                    dict(BUMP, center=2.**(1./6.)), dict(BUMP, center=1.), dict(BUMP, width=0.),
                    dict(BUMP, width=-1.), dict(BUMP, cutoff=None),
                    dict(BUMP, cutoff=dict(SALR["cutoff"], unit="nm")),
                    dict(BUMP, cutoff=dict(SALR["cutoff"], switch_from=2.))):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "lj_gauss"):
                normalize_simulation_options(settings(bad))
        for key in ("height", "center", "width"):
            for bad in (True, math.nan, math.inf, None, "1"):
                with self.assertRaisesRegex(ValueError, key):
                    lj_gauss_options(settings(dict(BUMP, **{key: bad})))
        for key in ("wca", "lennard_jones_6", "lennard_jones_12", "lennard_jones_cutoff", "colloid"):
            with self.assertRaisesRegex(ValueError, "lj_gauss"):
                set_interactions(dict(settings(BUMP), **{key: True}), pair())
        for alpha in (0., -1., math.inf, False):
            with self.assertRaisesRegex(ValueError, "lennard_jones_alpha"):
                set_interactions(dict(settings(BUMP), lennard_jones_alpha=alpha), pair())
        with self.assertWarnsRegex(RuntimeWarning, "half the box"):
            set_interactions(dict(settings(SALR), box_length=10.), pair())

    def test_driver_restart_and_reaction_with_frozen_rpy(self):
        root = Path(__file__).resolve().parents[1]
        run, restart, nam = [runpy.run_path(str(root / script))["main"]
                             for script in ("BD.py", "BD-restart.py", "BD-NAM.py")]
        runner = CliRunner()
        with TemporaryDirectory() as tmp:
            st, cfg, xyz, enr, rst = [Path(tmp) / ("pair." + ext)
                                      for ext in ("str", "json", "xyz", "enr", "rst")]
            st.write_text("sub A 8 13 0 0 0.75 0 2 0.25 1\nsub B 31 -11.3 0 0 1.25 0 4 1 1\n")
            opts = dict(settings(SALR, .6), input_str_filename=str(st),
                        output_xyz_filename=str(xyz), T=298., viscosity=0.01,
                        dt=0.001, seed=13, energy_unit="kcal/mol",
                        hydrodynamics="rpy", propagation_scheme="midpoint", diff_freq=100)
            cfg.write_text(json.dumps(dict(opts, output_enr_filename=str(enr),
                                           output_rst_filename=str(rst), enr_write_freq=1,
                                           number_of_steps=8, rst_write_freq=5)))
            result = runner.invoke(run, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            expected = xyz.read_bytes(), enr.read_bytes()
            # Current positions drive the energy even when RPY is frozen.
            frames = xyz.read_text().splitlines()
            energies = np.loadtxt(enr, skiprows=1)[:, 1]
            self.assertEqual(len(energies), 8)
            self.assertGreater(np.ptp(energies), 0.)
            for i, u in enumerate(energies):
                x, y = [np.array(row.split()[1:], float) for row in frames[4*i+2:4*i+4]]
                p = y-x
                r = np.linalg.norm(p-30.*np.rint(p/30.))
                self.assertAlmostEqual(u, reference(r, SALR), places=11)
            for patch in (dict(lj_gauss=dict(SALR, height=.1)), dict(lj_gauss=dict(SALR, width=.1)),
                          dict(lj_gauss=dict(SALR, center=1.5)), dict(lj_gauss=BUMP),
                          dict(lennard_jones_alpha=2.)):
                cfg.write_text(json.dumps(patch))
                result = runner.invoke(restart, [str(rst), "-j", str(cfg)])
                self.assertIsInstance(result.exception, ValueError)
                self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            cfg.write_text(json.dumps(dict(lj_gauss=SALR, verlet_skin=0.)))
            result = runner.invoke(restart, [str(rst), "-j", str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            rule = "capture | A+B->C | dist A B < 6.4 | end_simulation"
            cfg.write_text(json.dumps(dict(opts, reaction_configuration_strings=[rule])))
            result = runner.invoke(nam, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertIn("'capture': 1", result.output)


if __name__ == "__main__":
    unittest.main()
