.. _verlet:

Verlet neighbor lists
=====================

Use ``verlet_skin`` to reuse nearby pairs for :ref:`hard spheres
<sphere-reflections>`, :ref:`wca` and finite-range :ref:`Lennard-Jones
<lj-cutoffs>`, :ref:`lj-gauss`, :ref:`colloidal interactions <colloid>` or
:ref:`debye-huckel`.
Each list stores indices. The simulation tests the current geometry and
the original physical cutoff on every query. This saves the
most time when a small fraction of all pairs are within range.

Enabling a list
---------------

After upgrading an existing installation, rebuild and reinstall both the
Python package and ``libpyBrown``. In a configured source tree run
``make && make install``. See :ref:`installation` for a new build.

Add ``verlet_skin`` to the top level of the JSON file for ``BD.py`` or
``BD-NAM.py``. For hard spheres alone, merge these settings into a
simulation input. The default collision method is ``resample``.

.. code-block:: json

   {
       "check_overlaps": true,
       "verlet_skin": 1.0
   }

To trace collisions along the proposed path, also set
``"collision_method": "reflect"``. Both methods work without any pair
potential. For the :ref:`WCA example <wca>` use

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
multiples of :math:`\sigma_{ij}`. With :math:`\sigma_{ij}=3` Å, the LJ
example gives a physical cutoff of 7.5 Å and a search radius of 8.5 Å.
Between these distances the pair can be on the list and still contribute
zero force and energy.

Omit ``verlet_skin`` or set it to zero for the default full pair scan.
A positive skin requires overlap checks, WCA or a finite cutoff for LJ,
LJ-Gauss, colloids or Debye–Hückel electrostatics. Each finite-range
force gets its own list. For example, a WCA list uses the LJ parameters
and a Debye–Hückel list uses the electrostatic cutoff and excludes
neutral beads. Both lists use the same skin in Å.

With ``check_overlaps`` enabled, a separate hard-sphere list uses the
same skin even when a force list is present. Untruncated forces
still visit all eligible pairs. All three cutoff methods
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
including setting it to zero. Keep the saved box length, overlap checking
setting and pair law.

Hard-sphere checks
------------------

The contact list uses the **hydrodynamic** radii :math:`a_i`, including
beads with zero LJ well depth. With ``overlap_treshold`` equal to
:math:`g`, the search and physical conditions are

.. math::

   r_\mathrm{search} &= a_i+a_j+\max(g,0)+s,\\
   \mathrm{overlap} &\iff r_{ij} \le a_i+a_j+g.

Keeping the full radii for a negative gap safely covers unequal spheres.
The exact test still uses the signed gap. The stored indices refer to
the original bead order. Both searches consult the same exclusion mask
for bonds and fixed–fixed pairs.

* **Resampling.** The initial configuration, midpoint predictor and every
  attempted endpoint are checked against the list reference. A rejected
  trial can trigger a rebuild. The next trial is validated against that
  new reference, including the displacement from undoing the rejected move.
* **Reflection.** Endpoints alone can miss a passage through a sphere.
  For each straight segment, both endpoints of each bead must stay
  within the same unwrapped ball of radius :math:`s/2` around one image
  of its reference center. By convexity the entire segment stays there.
  If the bound fails, pyBrown can center a new list on the segment
  midpoints. If any bead travels at least :math:`s` along the segment,
  a full scan resolves that segment with the same random draw. After a
  reflection, the next segment is checked again for all beads, including
  those moved by hydrodynamic coupling. Ties keep the full scan's order.

For example, the following proposal starts and ends 3 Å from a fixed
sphere, with a collision in between. The first 1 Å brings the centers
to contact. Reflection reverses the remaining 5 Å.

.. testcode::

   import numpy as np
   from pyBrown.bead import Bead, build_connection_matrix, reflect_sphere_step
   from pyBrown.neighbor_list import OverlapList

   sites = [Bead([-3., 0., 0.], 1.), Bead([0., 0., 0.], 1., mobile=False)]
   mask = build_connection_matrix(sites)
   contacts = OverlapList(20., 1.)
   final = reflect_sphere_step(sites, [0], mask, 20., 0., [6., 0., 0.],
                               np.ones(3), 10, overlap_list=contacts)
   np.testing.assert_allclose(final, [[-7., 0., 0.]], atol=1e-12)
   assert contacts.fallbacks > 0

During a simulation, inspect ``box.overlap_list.rebuilds``,
``box.overlap_list.pair_count`` and ``box.overlap_list.fallbacks`` to
count builds, current candidates and full scans. The counters reset
on restart and after a reaction rebuilds the box.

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
The hard-sphere exclusion mask still has shape :math:`N\times N`.
The neighbor list reduces work during propagation. It does not remove
the memory cost of this mask, or change the physics of either collision
method.

Download :download:`benchmark_verlet.py </_static/verlet/benchmark_verlet.py>`
and run it with the installed package and library on the search paths.
For a single-thread comparison use

.. code-block:: console

   $ export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   $ python benchmark_verlet.py --models hs --sizes 50 100 200 500
   $ python benchmark_verlet.py --models hs --collision reflect
   $ python benchmark_verlet.py --models wca lj --only-contacts
   $ python benchmark_verlet.py --models hs --hydro rpy_beenakker --repeats 3

The script compares the same seeded trajectories with full and buffered
searches. Use ``--only-contacts`` to keep WCA or LJ force lists active
in both runs and isolate the effect of speeding up collision checks.

The benchmark places pairs on a grid with a 10.5 Å separation before
jitter. The hard-sphere case (``hs``) uses a hydrodynamic radius of
4.9 Å to sample collisions. WCA and switched LJ use a 4.5 Å hydrodynamic
radius and a 10 Å LJ diameter. The timestep is 0.01 ps. By default the
script measures 100 Ermak steps per run, with any HI updates every 100
steps. Use ``--scheme midpoint`` or set ``--diff-freq`` to change these.

The timed blocks alternate between runs every ten steps. Each row gives
median milliseconds per step, the ratio of the two medians, force and
contact build counts, full-scan fallbacks, and the number of noise vectors
drawn. Contact builds include the initial configuration check during
setup. Only propagation is timed. The script compares all step energies,
final coordinates, final forces and draw counts outside the timed blocks.
