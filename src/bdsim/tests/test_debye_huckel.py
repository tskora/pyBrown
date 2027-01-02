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

"""Debye-Huckel electrostatics, superposition and trajectory regressions."""

import json
import math
from pathlib import Path
import pickle
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

from click.testing import CliRunner
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyBrown.bead import Bead, compute_pointer_immobile_pbc_matrix, compute_pointer_pbc_matrix
from pyBrown.box import Box
from pyBrown.input import debye_huckel_options, normalize_simulation_options, read_str_file
from pyBrown.interactions import debye_huckel_energy, debye_huckel_force, set_interactions


DH = dict(relative_permittivity=78.5, debye_length=8.)
SWITCH = dict(DH, cutoff=dict(method="switch", unit="angstrom", switch_from=6., distance=8.))
# SI reference independent of the production conversion helpers.
C_J_A = 2.30707755078e-18
J_PER_UNIT = {"joule": 1., "eV": 1.602176634e-19, "kcal/mol": 6.9477e-21}


def pair():
    return (Bead([0., 0., 0.], .75, "A", 1., .25, bead_id=8, charge=1.5),
            Bead([3.2, 0., 0.], 1.25, "B", 2., 1., bead_id=31, charge=-.5))


def settings(**overrides):
    data = dict(box_length=30., T=298., viscosity=.01, seed=13, hydrodynamics="nohi",
                propagation_scheme="ermak", m_midpoint=100, immobile_labels=[],
                check_overlaps=False, overlap_treshold=0., max_move_attempts=1000,
                external_force=[0, 0, 0], energy_unit="kcal/mol", debug=False,
                verbose=False, custom_interactions=False, lennard_jones_alpha=4.,
                lennard_jones_6=False, lennard_jones_12=False)
    data.update(overrides)
    return data


def reference(r, q, model, unit="kcal/mol"):
    """Scalar Coulomb expression and independently expanded potential switch."""
    k = model["kappa"] if "kappa" in model else 1./model["debye_length"]
    scale = C_J_A*q/(J_PER_UNIT[unit]*model["relative_permittivity"])
    def raw(x):
        return scale*math.exp(-k*x)/x
    if "cutoff" not in model:
        return raw(r)
    cut = model["cutoff"]
    rc = cut["distance"]
    if r >= rc:
        return 0.
    if cut["method"] == "shift":
        return raw(r)-raw(rc)
    if cut["method"] == "switch":
        t = max(0., (r-cut["switch_from"])/(rc-cut["switch_from"]))
        return raw(r)*(1.-10*t**3+15*t**4-6*t**5)
    return raw(r)


def evaluate(terms, moving, fixed=()):
    """Sum force and energy with no dense vectors available to buffered terms."""
    f = np.zeros(3*len(moving))
    energy = 0.
    for term in terms:
        rij = rik = None
        if getattr(term, "verlet", None) is None:
            rij = compute_pointer_pbc_matrix(moving, 30.)
            if fixed:
                rik = compute_pointer_immobile_pbc_matrix(moving, fixed, 30.)
        energy += term.compute_forces_and_energy(moving, rij, f, fixed, rik)
    return energy, f


class TestDebyeHuckel(unittest.TestCase):

    def test_structure_charge_default_and_legacy_pickle(self):
        with TemporaryDirectory() as tmp:
            st = Path(tmp)/"charges.str"
            st.write_text("sub A 8 0 0 0 .75 1.5 2 .25 1\nsub B 31 3.2 0 0 1.25 -.5 4 1 1\n")
            a, b = read_str_file(str(st))
        self.assertEqual((a.charge, b.charge), (1.5, -.5))
        self.assertEqual((a.epsilon_LJ, b.hard_core_radius), (.25, 2.))
        self.assertEqual(set_interactions(settings(), [a, b]), [])
        self.assertEqual(pickle.loads(pickle.dumps(a)).charge, 1.5)
        del a.charge
        self.assertEqual(pickle.loads(pickle.dumps(a)).charge, 0.)
        self.assertEqual(Bead([0., 0., 0.], 1.).charge, 0.)

    def test_coulomb_limit_and_all_units(self):
        a, b = pair()
        a.charge = b.charge = 1.
        p = np.array([1., 0., 0.])
        vacuum = dict(relative_permittivity=1., kappa=0.)
        for unit, expected in (("joule", C_J_A), ("eV", 14.39964547), ("kcal/mol", 332.063713)):
            # pyBrown uses the historical rounded 6.9477e-21 J per kcal/mol.
            tol = 1.e-6 if unit == "kcal/mol" else 1.e-8
            np.testing.assert_allclose(debye_huckel_energy(a, b, p, vacuum, unit),
                                       expected, rtol=tol, atol=0.)
            np.testing.assert_allclose(debye_huckel_force(a, b, p, vacuum, unit),
                                       [-expected, 0., 0.], rtol=tol, atol=0.)
        self.assertEqual(debye_huckel_energy(a, b, p, DH),
                         debye_huckel_energy(a, b, p, DH, "joule"))

    def test_screening_permittivity_sign_and_fractional_charges(self):
        a, b = pair()
        p = np.array([8., 0., 0.])
        u = debye_huckel_energy(a, b, p, DH, "eV")
        f = debye_huckel_force(a, b, p, DH, "eV")
        self.assertLess(u, 0.)
        self.assertGreater(f[0], 0.)
        self.assertAlmostEqual(f[0], -u*2./8.)
        self.assertEqual(u, debye_huckel_energy(a, b, p, dict(relative_permittivity=78.5, kappa=.125), "eV"))
        self.assertAlmostEqual(2*u, debye_huckel_energy(a, b, p, dict(DH, relative_permittivity=39.25), "eV"))
        self.assertAlmostEqual(math.e*u, debye_huckel_energy(a, b, p, dict(relative_permittivity=78.5, kappa=0.), "eV"))
        b.charge *= -2.
        self.assertEqual(debye_huckel_energy(a, b, p, DH, "eV"), -2.*u)
        np.testing.assert_array_equal(debye_huckel_force(a, b, p, DH, "eV"), -2.*f)

    def test_force_against_cartesian_energy_differences(self):
        a, b = pair()
        for method in (None, "truncate", "shift", "switch"):
            model = DH.copy()
            if method:
                model["cutoff"] = dict(unit="angstrom", method=method, distance=8.)
                if method == "switch":
                    model["cutoff"]["switch_from"] = 6.
            for r in (2., 5., 6.5, 7.8, 8.1):
                with self.subTest(method=method, r=r):
                    p = r*np.array([2., -3., 6.])/7.
                    def u(v):
                        return reference(np.linalg.norm(v), -.75, model)
                    step = 1.e-4
                    # Moving bead 1 by +delta reduces its pointer by delta.
                    grad = [(u(p-2*e)-8*u(p-e)+8*u(p+e)-u(p+2*e))/(12.*step)
                            for e in step*np.eye(3)]
                    force = debye_huckel_force(a, b, p, model, "kcal/mol")
                    np.testing.assert_allclose(force, grad, rtol=2.e-8, atol=2.e-10)
                    np.testing.assert_array_equal(force, -debye_huckel_force(b, a, -p, model, "kcal/mol"))
                    np.testing.assert_allclose(debye_huckel_energy(a, b, p, model, "kcal/mol"),
                                               u(p), rtol=2.e-8, atol=1.e-14)
            if method:
                for r in (8., 9.):
                    self.assertEqual(debye_huckel_energy(a, b, [r, 0., 0.], model), 0.)
                    np.testing.assert_array_equal(debye_huckel_force(a, b, [r, 0., 0.], model), 0.)

    def test_shift_and_smooth_endpoints(self):
        a, b = pair()
        shifted = dict(DH, cutoff=dict(unit="angstrom", method="shift", distance=8.))
        p = [np.nextafter(8., 0.), 0., 0.]
        self.assertLess(debye_huckel_energy(a, b, p, shifted), 0.)
        np.testing.assert_array_equal(debye_huckel_force(a, b, p, shifted), debye_huckel_force(a, b, p, DH))
        self.assertLess(abs(debye_huckel_force(a, b, p, SWITCH)[0]), 1.e-48)
        p = [6., 0., 0.]
        self.assertEqual(debye_huckel_energy(a, b, p, SWITCH), debye_huckel_energy(a, b, p, DH))
        np.testing.assert_array_equal(debye_huckel_force(a, b, p, SWITCH), debye_huckel_force(a, b, p, DH))

    def test_neutral_sites_and_coincidence(self):
        a, b = pair()
        p = np.zeros(3)
        b.r[:] = 0.
        for skin in (0., .5):
            term, = set_interactions(settings(debye_huckel=SWITCH, verlet_skin=skin), [a, b])
            with self.assertRaisesRegex(ValueError, "coincident"):
                evaluate([term], [a, b])
            with self.assertRaisesRegex(ValueError, "coincident"):
                debye_huckel_force(a, b, p, SWITCH)
            b.charge = 0.
            self.assertEqual(debye_huckel_energy(a, b, p, SWITCH), 0.)
            np.testing.assert_array_equal(debye_huckel_force(a, b, p, SWITCH), 0.)
            u, f = evaluate([term], [a, b])
            self.assertEqual(u, 0.)
            np.testing.assert_array_equal(f, 0.)
            b.charge = -.5

    def test_box_force_unit_consistency_and_integer_external_field(self):
        # Integer zeros in JSON must not truncate fractional force increments.
        for field in ([0, 0, 0], [0., 0., 0.]):
            for unit in J_PER_UNIT:
                a, b = pair()
                box = Box([a, b], settings(debye_huckel=DH, external_force=field, energy_unit=unit))
                box.propagate(.001)
                u = reference(3.2, -.75, DH, "joule")
                fx = -u*(1./3.2 + 1./8.)
                np.testing.assert_allclose(box.E*J_PER_UNIT[unit], u, rtol=1.e-8, atol=0.)
                np.testing.assert_allclose(box.F, [fx, 0., 0., -fx, 0., 0.], rtol=1.e-8, atol=0.)

    def test_mobile_fixed_pbc_negative_and_zero_lj_sites(self):
        # The two fixed beads coincide, and must never interact with each other.
        a = Bead([14., 0., 0.], 1., hard_core_radius=0., charge=-1.)
        b = Bead([-12., 1., 0.], 2., hard_core_radius=0., charge=-2.)
        c = Bead([-10., -2., 0.], 1., charge=0.)
        moving = [a, b, c]
        fixed = [Bead([-11., 3., 0.], 1., charge=q, mobile=False) for q in (1., -.25)]
        sites = moving+fixed
        forces = np.zeros((3, 3))
        energy = 0.
        for i, first in enumerate(moving):
            for j in range(i+1, len(sites)):
                other = sites[j]
                p = other.r-first.r
                p -= 30.*np.rint(p/30.)
                r = np.linalg.norm(p)
                u = reference(r, first.charge*other.charge, DH)
                f = -u*(1.+r/8.)*p/r**2
                energy += u
                forces[i] += f
                if other.mobile:
                    forces[j] -= f
        for skin in (0., .5):
            terms = set_interactions(settings(debye_huckel=SWITCH, verlet_skin=skin), sites)
            actual, f = evaluate(terms, moving, fixed)
            np.testing.assert_allclose(actual, energy, rtol=2.e-8)
            np.testing.assert_allclose(f.reshape(-1, 3), forces, rtol=2.e-8, atol=1.e-14)
            if skin:
                self.assertEqual(actual, dense_u)
                np.testing.assert_array_equal(f, dense_f)
            else:
                dense_u, dense_f = actual, f

    def test_additive_terms_and_independent_lists(self):
        sites = list(pair())
        lj = dict(lennard_jones_6=True, lennard_jones_12=True)
        for base in (dict(wca=True), lj, dict(lj, lennard_jones_cutoff=SWITCH["cutoff"]),
                     dict(lj_gauss=dict(height=1., center=1.6, width=.2, cutoff=SWITCH["cutoff"])),
                     dict(colloid=dict(hamaker=.1, sigma=.3, cutoff=SWITCH["cutoff"]))):
            for model in (SWITCH, DH):
                with self.subTest(base=base, model=model):
                    combined = settings(**base, debye_huckel=model, check_overlaps=True)
                    terms = set_interactions(combined, sites)
                    self.assertEqual(len(terms), 2)
                    buffered = set_interactions(dict(combined, verlet_skin=.8), sites)
                    if model is SWITCH and base != lj:
                        self.assertIsNotNone(buffered[0].verlet)
                        self.assertIsNotNone(buffered[1].verlet)
                        self.assertIsNot(buffered[0].verlet, buffered[1].verlet)
                    for r in (3.2, 6.7, 9.):
                        sites[1].r[0] = r
                        u, f = evaluate(terms, sites)
                        u0, f0 = evaluate(set_interactions(settings(**base), sites), sites)
                        u1, f1 = evaluate(set_interactions(settings(debye_huckel=model), sites), sites)
                        self.assertAlmostEqual(u, u0+u1)
                        np.testing.assert_allclose(f, f0+f1, atol=1.e-14)
                        eu, ef = evaluate(buffered, sites)
                        self.assertEqual(eu, u)
                        np.testing.assert_array_equal(ef, f)

    def test_verlet_rechecks_distance_and_charge_changes(self):
        a, b = pair()
        term, = set_interactions(settings(debye_huckel=SWITCH, verlet_skin=1.), [a, b])
        for r in (8.15, 7.8, 8., 7.9):
            b.r[0] = r
            u, f = evaluate([term], [a, b])
            self.assertAlmostEqual(u, reference(r, -.75, SWITCH), places=11)
            np.testing.assert_array_equal(f[:3], -f[3:])
            self.assertEqual(term.verlet.rebuilds, 1)
        b.charge *= -1.
        self.assertEqual(evaluate([term], [a, b])[0], -u)
        self.assertEqual(term.verlet.rebuilds, 1)
        b.charge = 0.
        self.assertEqual(evaluate([term], [a, b])[0], 0.)
        b.charge = -.5
        self.assertEqual(evaluate([term], [a, b])[0], u)
        self.assertEqual(term.verlet.rebuilds, 3)

    def test_validation(self):
        for bad in (None, {}, False, 8., dict(DH, kappa=.1), dict(DH, typo=4.),
                    dict(relative_permittivity=78.5), dict(DH, cutoff=None),
                    dict(DH, cutoff=dict(SWITCH["cutoff"], unit="sigma")),
                    dict(DH, cutoff=dict(SWITCH["cutoff"], switch_from=8.))):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "debye_huckel"):
                normalize_simulation_options(settings(debye_huckel=bad))
        for key in ("debye_length", "kappa", "relative_permittivity"):
            for bad in (math.inf, math.nan, True, -1., "8", None, 0.):
                if key == "kappa" and bad == 0.:
                    continue
                spec = dict(relative_permittivity=78.5, kappa=.125) if key == "kappa" else DH.copy()
                spec[key] = bad
                with self.subTest(key=key, bad=bad), self.assertRaisesRegex(ValueError, "debye_huckel"):
                    debye_huckel_options(settings(debye_huckel=spec))
        with self.assertRaisesRegex(ValueError, "energy_unit"):
            set_interactions(settings(debye_huckel=DH, energy_unit="kJ"), pair())
        with self.assertRaisesRegex(ValueError, "verlet_skin"):
            set_interactions(settings(debye_huckel=DH, verlet_skin=1.), pair())
        with self.assertWarnsRegex(RuntimeWarning, "half the box"):
            set_interactions(settings(debye_huckel=SWITCH, box_length=12.), pair())
        a, b = pair()
        a.charge = math.nan
        with self.assertRaisesRegex(ValueError, "charges"):
            set_interactions(settings(debye_huckel=DH), [a, b])

    def test_driver_restart_and_reaction_with_frozen_rpy(self):
        root = Path(__file__).resolve().parents[1]
        run, restart, nam = [runpy.run_path(str(root / script))["main"]
                             for script in ("BD.py", "BD-restart.py", "BD-NAM.py")]
        runner = CliRunner()
        with TemporaryDirectory() as tmp:
            st, cfg, xyz, enr, rst = [Path(tmp) / ("pair." + ext)
                                      for ext in ("str", "json", "xyz", "enr", "rst")]
            st.write_text("sub A 8 13 0 0 .75 1.5 2 .25 1\nsub B 31 -10.3 0 0 1.25 -.5 4 1 1\n")
            opts = settings(debye_huckel=SWITCH, wca=True, verlet_skin=.6,
                            input_str_filename=str(st), output_xyz_filename=str(xyz),
                            dt=.001, hydrodynamics="rpy", propagation_scheme="midpoint", diff_freq=100)
            cfg.write_text(json.dumps(dict(opts, output_enr_filename=str(enr),
                                           output_rst_filename=str(rst), enr_write_freq=1,
                                           number_of_steps=8, rst_write_freq=5)))
            result = runner.invoke(run, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            expected = xyz.read_bytes(), enr.read_bytes()
            # This pair crosses a periodic face and is outside the WCA cutoff.
            frames = xyz.read_text().splitlines()
            energies = np.loadtxt(enr, skiprows=1)[:, 1]
            self.assertEqual(len(energies), 8)
            self.assertGreater(np.ptp(energies), 0.)
            for i, u in enumerate(energies):
                x, y = [np.array(row.split()[1:], float) for row in frames[4*i+2:4*i+4]]
                p = y-x
                r = np.linalg.norm(p-30.*np.rint(p/30.))
                self.assertAlmostEqual(u, reference(r, -.75, SWITCH), places=9)
            for patch in (dict(debye_huckel=dict(SWITCH, relative_permittivity=20.)),
                          dict(debye_huckel=dict(SWITCH, debye_length=9.)),
                          dict(debye_huckel=DH), dict(energy_unit="eV")):
                cfg.write_text(json.dumps(patch))
                result = runner.invoke(restart, [str(rst), "-j", str(cfg)])
                self.assertIsInstance(result.exception, ValueError)
                self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            equivalent = dict(relative_permittivity=78.5, kappa=.125, cutoff=SWITCH["cutoff"])
            cfg.write_text(json.dumps(dict(debye_huckel=equivalent, verlet_skin=0.)))
            result = runner.invoke(restart, [str(rst), "-j", str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertEqual((xyz.read_bytes(), enr.read_bytes()), expected)
            rule = "capture | A+B->C | dist A B < 7 | end_simulation"
            cfg.write_text(json.dumps(dict(opts, reaction_configuration_strings=[rule])))
            result = runner.invoke(nam, [str(cfg)])
            self.assertEqual(result.exit_code, 0, repr(result.exception))
            self.assertIn("'capture': 1", result.output)


if __name__ == "__main__":
    unittest.main()
