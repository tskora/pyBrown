.. _verlet:

Verlet neighbor lists
=====================

For :ref:`wca` or :ref:`Lennard-Jones with a cutoff <lj-cutoffs>`, pyBrown
can reuse a list of nearby pairs across steps. This saves the most time
when only a small fraction of pairs are within range. The list stores pair
indices. Each force evaluation still uses the **current** separation
and the original physical cutoff.

Enabling a list
---------------

After upgrading an existing installation, rebuild and reinstall both the
Python package and ``libpyBrown``. In a configured source tree run
``make && make install``. See :ref:`installation` for a new build.

Add ``verlet_skin`` to the top level of the JSON file for ``BD.py`` or
``BD-NAM.py``. For the :ref:`WCA example <wca>` the interaction settings
can be as short as

.. code-block:: json

   {
       "wca": true,
       "verlet_skin": 1.0
   }

For the :ref:`switched LJ example <lj-cutoffs>` keep the cutoff object
and add the buffer alongside it.

.. code-block:: json

   {
       "lennard_jones_6": true,
       "lennard_jones_12": true,
       "lennard_jones_cutoff": {
           "unit": "sigma", "distance": 2.5,
           "method": "switch", "switch_from": 2.0
       },
       "verlet_skin": 1.0
   }

The skin is a finite distance in **Å**, even for a cutoff expressed in
multiples of :math:`\sigma_{ij}`. With :math:`\sigma_{ij}=3` Å, the second
example gives a physical cutoff of 7.5 Å and a search radius of 8.5 Å.
Between these distances the pair can be on the list and still contribute
zero force and energy.

Omit ``verlet_skin`` or set it to zero for the default full pair scan.
A positive skin requires WCA or a finite LJ cutoff. All three LJ methods
(``truncate``, ``shift`` and ``switch``) support lists, including runs with
only the attractive or repulsive term enabled.

When the list changes
---------------------

At the first force evaluation, the native code partitions the periodic
box into cells and collects all eligible pairs within
:math:`r_{c,ij}+s`, where :math:`s` is the skin. Each mobile–mobile
pair appears once. A mobile bead can also interact with a fixed bead.
Fixed–fixed pairs are omitted.

Before each later force evaluation, pyBrown measures each center's
minimum-image displacement from its position **at the last build**.
It rebuilds when any displacement reaches :math:`s/2`. With a 1 Å
skin this happens at 0.5 Å. Below the threshold the two endpoints
together can close the gap by less than :math:`s`, so a pair left out
of the list cannot enter the physical cutoff. This bound also applies
when a bead wraps across a periodic face.

The search accounts for changes in interaction radii and enabled sites.
A reaction that rebuilds the bead groups also resets the list. A checkpoint
stores the settings and discards the cached pairs. ``BD-restart.py``
rebuilds them on demand. You can change the skin alone in the JSON patch,
including setting it to zero. Keep the saved box length and pair law.

Checking a boundary crossing
-----------------------------

Here the initial separation is 2.125 Å. When bead A moves by 0.1875 Å
through a face of the box, the distance falls to 1.9375 Å. The pair
starts contributing without a second list build.

.. testcode::

   import numpy as np
   from pyBrown.bead import Bead
   from pyBrown.interactions import set_interactions

   a = Bead([9.875, 0., 0.], 0.7, hard_core_radius=1., epsilon_LJ=0.3)
   b = Bead([-8., 0., 0.], 0.7, hard_core_radius=1., epsilon_LJ=0.3)
   settings = dict(box_length=20., custom_interactions=False, verlet_skin=0.5,
                   lennard_jones_6=True, lennard_jones_12=True,
                   lennard_jones_cutoff=dict(unit="angstrom", distance=2.,
                                             method="truncate"))
   term, = set_interactions(settings, [a, b])
   force = np.zeros(6)
   assert term.compute_forces_and_energy([a, b], None, force) == 0.
   assert term.verlet.pair_count == 1
   a.r[0] = -9.9375
   assert term.compute_forces_and_energy([a, b], None, force) > 0.
   np.testing.assert_array_equal(force[:3], -force[3:])
   assert term.verlet.rebuilds == 1

Measuring the benefit
---------------------

A larger skin reduces the number of builds and increases the number of
candidate pairs checked on every step. Compare several skins at the
timestep and density you plan to use. Small systems or frequent rebuilds
can make the full scan faster.

Bonded forces, custom interactions and reactions still receive full
displacement matrices. Hydrodynamic updates still use all mobile pairs.
Overlap tests and :ref:`sphere reflections <sphere-reflections>` keep
their own collision checks. These costs can dominate the time per step.

Download :download:`benchmark_verlet.py </_static/verlet/benchmark_verlet.py>`
and run it with the installed package and library on the search paths.
For a single-thread comparison use

.. code-block:: console

   $ export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   $ python benchmark_verlet.py --sizes 50 100 200 500 1000
   $ python benchmark_verlet.py --hydro rpy_beenakker --sizes 100 500 --repeats 3

The script compares the same seeded Ermak trajectories with and without
the list. It starts with separated pairs on a grid, a 10 Å LJ diameter,
a 10.5 Å distance within each pair before jitter, and a 0.01 ps step.
It includes overlap checks and the first build. By default it measures
100 steps per run, with any HI updates every 100 steps. Change
``--diff-freq`` to vary that interval.

Each row reports median milliseconds per step, the ratio of the two
medians and the number of list builds. The script checks every energy,
the final coordinates and forces, and the number of random draws.
File output and these comparisons are outside the timed interval.
