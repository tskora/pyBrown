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


"""Physical and integration checks for the two-sphere potential."""

import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

from click.testing import CliRunner
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyBrown.bead import Bead, compute_pointer_immobile_pbc_matrix, compute_pointer_pbc_matrix
from pyBrown.input import colloid_options
from pyBrown.interactions import colloid_energy, colloid_force, set_interactions


A = 2.7
SIGMA = 1.4
ATTRACTION = dict(hamaker=A, repulsion="none")
LEADING = dict(hamaker=A, sigma=SIGMA, repulsion="leading", attraction=False)
EXACT = dict(LEADING, repulsion="exact")
BOTH = dict(hamaker=A, sigma=SIGMA)


def integral(r, a, b, power):
    """Integrate over the relative offset t of two volume elements.

    The measure is the intersection volume of two balls offset by t
    times the solid angle integral of |r+t|^-power. This quadrature uses
    neither the analytic Hamaker expression nor the repulsion polynomial.
    """
    s, d = a+b, abs(a-b)

    def shell(t):
        if t <= d:
            overlap = (4.*math.pi/3.) * min(a, b)**3
        else:
            overlap = math.pi * (s-t)**2 * (t*t + 2*s*t - 3*d*d) / (12.*t)
        angular = ((r-t)**(2-power) - (r+t)**(2-power)) / (r*t*(power-2))
        return 2.*math.pi * t*t * overlap * angular

    result, _ = quad(shell, 0., s, points=[d], epsabs=0., epsrel=1.e-12)
    return A/math.pi**2 * result * (-1. if power == 6 else SIGMA**6)


def bead(radius, x=0., y=0., mobile=True):
    # Hydrodynamic radii are deliberately independent of material radii.
    return Bead([x, y, 0.], .75, hard_core_radius=radius, epsilon_LJ=0., mobile=mobile)


def settings(model, skin=0.):
    return dict(colloid=model, box_length=40., custom_interactions=False,
                lennard_jones_6=False, lennard_jones_12=False, verlet_skin=skin)


def cutoff(method):
    spec = dict(method=method, distance=8., unit="angstrom")
    if method == "switch":
        spec["switch_from"] = 6.
    return spec


class TestColloid(unittest.TestCase):

    def test_exact_integrals_equal_and_unequal_spheres(self):
        for a, b, r in [(2., 2., 4.25), (1., 2., 3.1), (2., 11., 20.),
                        (.03, 20., 22.), (1., 1., 1000.)]:
            for power, model in [(6, ATTRACTION), (12, EXACT)]:
                with self.subTest(a=a, b=b, r=r, power=power):
                    observed = colloid_energy(bead(a), bead(b), [r, 0., 0.], model)
                    np.testing.assert_allclose(observed, integral(r, a, b, power),
                                               rtol=5.e-13, atol=0.)

    def test_far_field_point_particle_limits(self):
        # Direct subtraction in the Hamaker formula loses all digits here.
        r = 1.e6
        a, b = 1., 2.
        for n, model in [(6, ATTRACTION), (12, EXACT)]:
            p = np.array([r, 0., 0.])
            u = A * 16./9. * (a*b)**3 / r**n * (-1. if n == 6 else SIGMA**6)
            np.testing.assert_allclose(colloid_energy(bead(a), bead(b), p, model),
                                       u, atol=0., rtol=1.e-10)
            np.testing.assert_allclose(colloid_force(bead(a), bead(b), p, model),
                                       [-n*u/r, 0., 0.], atol=0., rtol=1.e-10)

    def test_leading_coefficient_and_contact_limit(self):
        a, b = 10., 20.
        for h in (.5, .25, 2.**-20):
            p = [a+b+h, 0., 0.]
            expected = A * (a*b/(a+b)) * SIGMA**6 / (1260.*h**7)
            u = colloid_energy(bead(a), bead(b), p, LEADING)
            f = colloid_force(bead(a), bead(b), p, LEADING)
            np.testing.assert_allclose(u, expected, rtol=2.e-15)
            np.testing.assert_allclose(f, [-7.*u/h, 0., 0.], rtol=2.e-15)
        np.testing.assert_allclose(colloid_energy(bead(a), bead(b), p, EXACT), u, rtol=2.e-7)
        np.testing.assert_allclose(colloid_force(bead(a), bead(b), p, EXACT), f, rtol=2.e-7)
        np.testing.assert_allclose(colloid_energy(bead(a), bead(b), p, ATTRACTION),
                                   -A*(a*b/(a+b))/(6.*h), rtol=6.e-6)

    def test_force_on_first_is_negative_position_gradient(self):
        a, b = bead(1.), bead(2.)
        for model in (ATTRACTION, LEADING, EXACT, BOTH, dict(BOTH, repulsion="exact")):
            for r in (3.4, 4.5, 6.75):
                p = r * np.array([2., 3., -6.])/7.
                for method in (None, "truncate", "shift", "switch"):
                    opts = dict(model, cutoff=cutoff(method)) if method else model
                    with self.subTest(model=opts, r=r):
                        force = colloid_force(a, b, p, opts)
                        # Moving bead 1 by +delta reduces its pointer by delta.
                        dr = (r - 3.) * 1.e-4
                        def u(q):
                            return colloid_energy(a, b, q, opts)
                        gradient = [(u(p-2*e)-8*u(p-e)+8*u(p+e)-u(p+2*e))/(12.*dr)
                                    for e in dr*np.eye(3)]
                        np.testing.assert_allclose(force, gradient, rtol=2.e-9, atol=0.)
                        np.testing.assert_array_equal(force, -colloid_force(b, a, -p, opts))

    def test_default_and_energy_scaling(self):
        a, b = bead(1.), bead(2.)
        p = [3.7, 0., 0.]
        u = colloid_energy(a, b, p, BOTH)
        self.assertAlmostEqual(u, sum(colloid_energy(a, b, p, spec)
                                      for spec in (ATTRACTION, LEADING)))
        a.a, b.a = 3., 9.
        a.epsilon_LJ, b.epsilon_LJ = 150., 7.
        self.assertAlmostEqual(colloid_energy(a, b, p, dict(BOTH, hamaker=2.*A)), 2.*u)
        for rep in (EXACT, LEADING):
            doubled = dict(rep, sigma=2.*SIGMA)
            self.assertAlmostEqual(colloid_energy(a, b, p, doubled),
                                   64.*colloid_energy(a, b, p, rep))

    def test_cutoff_values_and_switch(self):
        a, b = bead(1.), bead(2.)
        for method in ("truncate", "shift", "switch"):
            opts = dict(BOTH, cutoff=cutoff(method))
            for r in (8., 9.):
                self.assertEqual(colloid_energy(a, b, [r, 0., 0.], opts), 0.)
                np.testing.assert_array_equal(colloid_force(a, b, [r, 0., 0.], opts), 0.)
            p = [7., 0., 0.]
            u = colloid_energy(a, b, p, BOTH)
            ref = {"truncate": u, "switch": u/2.,
                   "shift": u-colloid_energy(a, b, [8., 0., 0.], BOTH)}
            self.assertAlmostEqual(colloid_energy(a, b, p, opts), ref[method])

    def test_periodic_mobile_fixed_dense_and_verlet(self):
        moving = [bead(1., 18.), bead(2., -18.4), bead(.7, 13., -.5)]
        fixed = [bead(1.3, -15., 3., False), bead(1.1, 13., 3., False)]
        sites = moving + fixed
        rij = compute_pointer_pbc_matrix(moving, 40.)
        rik = compute_pointer_immobile_pbc_matrix(moving, fixed, 40.)
        for rep in ("none", "leading", "exact"):
            for method in (None, "truncate", "shift", "switch"):
                model = dict(BOTH, repulsion=rep)
                if method:
                    model["cutoff"] = cutoff(method)
                expected = 0.
                forces = np.ones((len(moving), 3))
                for i, a in enumerate(moving):
                    for j in range(i+1, len(sites)):
                        b = sites[j]
                        p = b.r-a.r
                        p -= 40.*np.rint(p/40.)
                        expected += colloid_energy(a, b, p, model)
                        f = colloid_force(a, b, p, model)
                        forces[i] += f
                        if b.mobile:
                            forces[j] -= f
                for skin in ((0., 1.) if method else (0.,)):
                    with self.subTest(model=model, skin=skin):
                        term, = set_interactions(settings(model, skin), sites)
                        force = np.ones(3*len(moving))
                        energy = term.compute_forces_and_energy(
                            moving, None if skin else rij, force, fixed, None if skin else rik)
                        self.assertAlmostEqual(energy, expected)
                        np.testing.assert_allclose(force.reshape(-1, 3), forces,
                                                   atol=2.e-14, rtol=1.e-13)
                        if skin:
                            np.testing.assert_array_equal(force, dense)
                            self.assertEqual(energy, dense_energy)
                        else:
                            dense, dense_energy = force, energy

    def test_verlet_rechecks_current_distance(self):
        a, b = bead(1.), bead(1., 8.25)
        model = dict(BOTH, cutoff=cutoff("truncate"))
        term, = set_interactions(settings(model, 1.), [a, b])
        for r in (8.25, 7.9, 8.1):
            b.r[0] = r
            f = np.zeros(6)
            u = term.compute_forces_and_energy([a, b], None, f)
            self.assertEqual(u, colloid_energy(a, b, b.r-a.r, model))
            np.testing.assert_array_equal(f[:3], -f[3:])
            self.assertEqual(term.verlet.rebuilds, 1)
        with self.assertRaisesRegex(ValueError, "verlet_skin"):
            set_interactions(settings(BOTH, 1.), [a, b])
        term, = set_interactions(dict(settings(BOTH, 1.), check_overlaps=True), [a, b])
        self.assertIsNone(term.verlet)

    def test_contact_and_overlap_raise(self):
        for r in (0., 2.999, 3.):
            a, b = bead(1.), bead(2., r)
            for spec in (ATTRACTION, LEADING, EXACT):
                with self.assertRaisesRegex(ValueError, "positive surface gap"):
                    colloid_force(a, b, b.r-a.r, spec)
                for skin in (0., 1.):
                    term, = set_interactions(settings(dict(spec, cutoff=cutoff("shift")), skin), [a, b])
                    with self.assertRaisesRegex(ValueError, "positive surface gap"):
                        term.compute_forces_and_energy([a, b], compute_pointer_pbc_matrix([a, b], 40.), np.zeros(6))

    def test_invalid_parameters_and_range(self):
        for bad in (None, False, {}, 5., dict(BOTH, typo=1.), dict(ATTRACTION, attraction=False),
                    dict(BOTH, attraction="false"), dict(BOTH, repulsion=True),
                    dict(BOTH, repulsion="wrong"), dict(hamaker=A), dict(BOTH, cutoff=None),
                    dict(BOTH, cutoff=dict(cutoff("switch"), unit="sigma"))):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "colloid"):
                colloid_options(settings(bad))
        for bad in (0., -1., math.inf, math.nan, True, "2"):
            for key in ("hamaker", "sigma"):
                with self.assertRaisesRegex(ValueError, key):
                    colloid_options(settings(dict(BOTH, **{key: bad})))
        for key in ("wca", "lennard_jones_6", "lennard_jones_12", "lennard_jones_cutoff"):
            with self.assertRaisesRegex(ValueError, "colloid"):
                colloid_options(dict(settings(BOTH), **{key: True}))
        for invalid in (math.inf, 0., -1., math.nan):
            with self.assertRaisesRegex(ValueError, "material radii"):
                set_interactions(settings(BOTH), [bead(invalid)])
        spec = dict(BOTH, cutoff=cutoff("truncate"))
        with self.assertRaisesRegex(ValueError, "cutoff must exceed"):
            set_interactions(settings(spec), [bead(3.), bead(5., mobile=False)])
        with self.assertWarnsRegex(RuntimeWarning, "half the box"):
            set_interactions(dict(settings(spec), box_length=14.), [bead(1.), bead(2.)])

    def test_driver_restart_and_reaction_with_frozen_rpy(self):
        root = Path(__file__).resolve().parents[1]
        run, restart, nam = [runpy.run_path(str(root / script))["main"]
                             for script in ("BD.py", "BD-restart.py", "BD-NAM.py")]
        runner = CliRunner()
        with TemporaryDirectory() as tmp:
            st, cfg, xyz, enr, rst = [Path(tmp) / ("pair." + ext)
                                      for ext in ("str", "json", "xyz", "enr", "rst")]
            st.write_text("sub A 8 18 0 0 0.75 0 2 0 1\nsub B 31 -17.5 0 0 1.25 0 4 0 1\n")
            model = dict(BOTH, repulsion="exact", cutoff=cutoff("switch"))
            opts = dict(settings(model, .6), input_str_filename=str(st),
                        output_xyz_filename=str(xyz), T=298., viscosity=0.01,
                        dt=0.001, seed=13, energy_unit="kcal/mol",
                        hydrodynamics="rpy", propagation_scheme="midpoint", diff_freq=100)
            cfg.write_text(json.dumps(dict(opts, output_enr_filename=str(enr),
                                           output_rst_filename=str(rst), enr_write_freq=1,
                                           number_of_steps=8, rst_write_freq=5)))
            result = runner.invoke(run, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            expected = xyz.read_bytes(), enr.read_bytes()
            # At every step, compare the pre-step energy to independent
            # quadrature using the two positions written by the driver.
            frames = xyz.read_text().splitlines()
            energies = np.loadtxt(enr, skiprows=1)[:, 1]
            self.assertEqual(len(energies), 8)
            for i, u in enumerate(energies):
                x, y = [np.array(row.split()[1:], float) for row in frames[4*i+2:4*i+4]]
                p = y-x
                r = np.linalg.norm(p-40.*np.rint(p/40.))
                self.assertLess(r, 6.)
                self.assertAlmostEqual(u, sum(integral(r, 1., 2., power) for power in (6, 12)))
            for patch in (dict(model, hamaker=3.), dict(model, sigma=2.),
                          dict(model, repulsion="leading"), dict(model, cutoff=cutoff("shift"))):
                cfg.write_text(json.dumps(dict(colloid=patch)))
                result = runner.invoke(restart, [str(rst), "-j", str(cfg)])
                self.assertIsInstance(result.exception, ValueError)
                self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            cfg.write_text(json.dumps(dict(colloid=dict(model, attraction=True), verlet_skin=0.)))
            result = runner.invoke(restart, [str(rst), "-j", str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            rule = "capture | A+B->C | dist A B < 5 | end_simulation"
            cfg.write_text(json.dumps(dict(opts, reaction_configuration_strings=[rule])))
            result = runner.invoke(nam, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertIn("'capture': 1", result.output)


if __name__ == "__main__":
    unittest.main()
