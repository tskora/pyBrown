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


"""Compare full pyBrown steps with and without a Verlet list on one CPU.

Run from the repository root with the local Python and native libraries
on the search paths. Timings include overlap checks, scheduled hydrodynamic
updates and coordinate wrapping. Setup (including initial validation), output
files and correctness checks are outside the timed interval. Use --only-contacts
to keep the force lists enabled in both runs and isolate the collision search.
"""

import argparse
from itertools import product
import math
from time import perf_counter

import numpy as np

from pyBrown.bead import Bead
from pyBrown.box import Box


def setup(n, model, skin, hydro, collision="resample", scheme="ermak"):
    """Populate a periodic box with separated pairs at fixed number density."""
    length = 14. * n**(1/3)
    side = math.ceil(n**(1/3) - 1.e-10)
    pitch = length / side
    grid = np.array(list(product(range(side//2), range(side), range(side))), float)
    if n % 2 or len(grid) < n//2 or length < 50.:
        raise ValueError("Use a supported even size, for example 50, 100, 200, 500 or 1000")
    rng = np.random.default_rng(952)
    centers = (grid[rng.choice(len(grid), n//2, replace=False)] + .5)
    centers = centers * [2*pitch, pitch, pitch] - length/2
    xyz = np.repeat(centers, 2, axis=0)
    xyz[::2, 0] += 5.25
    xyz[1::2, 0] -= 5.25
    xyz += rng.uniform(-.08, .08, xyz.shape)
    # For pure hard spheres the smaller initial surface gap gives contact
    # events even on short runs. Preserve the original WCA/LJ benchmark.
    radius = 4.9 if model == 'hs' else 4.5
    beads = [Bead(r, radius, hard_core_radius=5., epsilon_LJ=.35, bead_id=i)
             for i, r in enumerate(xyz)]
    settings = dict(box_length=length, T=298.15, viscosity=.01, seed=1138,
                    immobile_labels=[], hydrodynamics=hydro, propagation_scheme=scheme,
                    m_midpoint=100, collision_method=collision,
                    check_overlaps=True, overlap_treshold=0., max_move_attempts=1000,
                    external_force=[0., 0., 0.], energy_unit='kcal/mol', debug=False,
                    verbose=False, custom_interactions=False, wca=model == 'wca',
                    lennard_jones_6=model == 'lj', lennard_jones_12=model == 'lj')
    if model == 'lj':
        settings['lennard_jones_cutoff'] = dict(unit='sigma', distance=2.5,
                                               method='switch', switch_from=2.)
    if skin:
        settings['verlet_skin'] = skin
    return Box(beads, settings)


def compare(n, model, args):
    """Alternate run order and verify each repetition before reporting medians."""
    times = np.zeros((args.repeats, 2))
    for rep in range(args.repeats):
        control = args.skin if args.only_contacts else 0.
        boxes = [setup(n, model, skin, args.hydro, args.collision, args.scheme)
                 for skin in (control, args.skin)]
        if args.only_contacts:
            # Switch only the contact search to its full scan in the control.
            # Both boxes retain the same force evaluator throughout this run.
            boxes[0].overlap_list = None
        energies = np.empty((2, args.steps))
        # Alternate short blocks so temporary changes in CPU load affect
        # both simulations. Step indices and HI refreshes remain continuous.
        for start in range(0, args.steps, 10):
            first = (rep + start//10) % 2
            stop = min(start + 10, args.steps)
            for k in (first, 1-first):
                box = boxes[k]
                t0 = perf_counter()
                for step in range(start, stop):
                    update = step % args.diff_freq == 0
                    box.propagate(.01, build_Dff=update, build_Dnf=True, cholesky=update)
                    energies[k, step] = box.E
                times[rep, k] += 1000.*(perf_counter() - t0) / args.steps
        np.testing.assert_array_equal(energies[0], energies[1])
        np.testing.assert_array_equal([b.r for b in boxes[0].beads], [b.r for b in boxes[1].beads])
        np.testing.assert_array_equal(boxes[0].F, boxes[1].F)
        np.testing.assert_equal(boxes[0].draw_count, boxes[1].draw_count)
        force_builds = boxes[1].interactions[0].verlet.rebuilds if model != 'hs' else 0
        contacts = boxes[1].overlap_list
        draws = boxes[1].draw_count // (3*n)
        del boxes, box
    dense, sparse = np.median(times, axis=0)
    print(f'{args.hydro} {args.scheme} {args.collision} {model} {n} '
          f'{dense:.4f} {sparse:.4f} {dense/sparse:.2f} {force_builds} '
          f'{contacts.rebuilds} {contacts.fallbacks} {draws}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes', type=int, nargs='+', default=[50, 100, 200, 500])
    parser.add_argument('--models', nargs='+', choices=['hs', 'wca', 'lj'], default=['hs', 'wca', 'lj'])
    parser.add_argument('--skin', type=float, default=1.)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--hydro', choices=['nohi', 'rpy_beenakker'], default='nohi')
    parser.add_argument('--diff-freq', type=int, default=100)
    parser.add_argument('--scheme', choices=['ermak', 'midpoint'], default='ermak')
    parser.add_argument('--collision', choices=['resample', 'reflect'], default='resample')
    parser.add_argument('--only-contacts', action='store_true',
                        help='Use force lists in both runs and change only the contact search')
    args = parser.parse_args()
    if min(args.steps, args.repeats, args.diff_freq, *args.sizes) <= 0 or not args.skin > 0.:
        parser.error('Sizes, skin, steps, repeats and diff-freq must be positive')
    print('Control uses a full contact scan and ' +
          ('buffered forces' if args.only_contacts else 'a full force scan'))
    print('hydro scheme collision model N control_ms/step verlet_ms/step speedup '
          'force_builds contact_builds fallbacks noise_vectors')
    for model, n in product(args.models, args.sizes):
        compare(n, model, args)
