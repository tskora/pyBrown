.. _lj-cutoffs:

Lennard-Jones cutoffs
---------------------

Omit ``lennard_jones_cutoff`` to keep the original Lennard-Jones (LJ)
calculation over all nearest-image pairs. To enable a finite range in
``BD.py`` or ``BD-NAM.py``, select at least one LJ power and specify
the cutoff. This example keeps the full LJ force up to
:math:`2\sigma_{ij}` and smoothly turns it off by :math:`2.5\sigma_{ij}`.

.. code-block:: json

   {
       "lennard_jones_6": true,
       "lennard_jones_12": true,
       "lennard_jones_cutoff": {
           "distance": 2.5, "unit": "sigma",
           "method": "switch", "switch_from": 2.0
       }
   }

The same setting works for the attractive term alone or the repulsive
term alone. It leaves hydrodynamics, hard contacts, bonds and custom
potentials unchanged. :ref:`wca` already has its own cutoff and cannot
be combined with this option.

Choosing distances
^^^^^^^^^^^^^^^^^^

* ``unit`` set to ``"sigma"`` scales both distances by
  :math:`\sigma_{ij}=(\sigma_i+\sigma_j)/2`, the mean of the LJ
  **diameters** from the two ``sub`` records. Larger pairs have a longer
  range, even if the hydrodynamic radii are equal.
* ``unit`` set to ``"angstrom"`` uses the same center distances in Å
  for every pair. For example, ``{"method": "shift", "unit": "angstrom",
  "distance": 12.0}`` shifts the energy to zero at 12 Å.
* ``distance`` must be positive. Supply ``switch_from`` only for
  ``switch``, with :math:`0\leq r_s < r_c` in the same units as
  ``distance``. Use finite numbers for all distances.

pyBrown uses the nearest periodic image. It issues a warning if an
interacting pair has :math:`r_c > L/2`. Increasing the box size or
reducing the cutoff keeps a second image outside the interaction range.
A bond does not suppress LJ. Pairs of two fixed beads are omitted.
Sites with zero well depth do not contribute.

Energy and force at the cutoff
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`U(r)` be the LJ energy for the selected powers, with the
mixing and scaling conventions in :func:`pyBrown.interactions.LJ_6_12_energy`.
At and beyond :math:`r_c`, **all three methods return exactly zero
energy and force**. For smaller distances they differ as follows.

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - Method
     - Energy below :math:`r_c`
     - Behavior at the cutoff
   * - ``truncate``
     - :math:`U(r)`
     - Energy and force generally jump. The stepper applies no impulse.
   * - ``shift``
     - :math:`U(r)-U(r_c)`
     - Energy is continuous. The unmodified force generally jumps.
   * - ``switch``
     - :math:`S(r)U(r)`
     - Energy and force both approach zero continuously.

With ``shift`` the offset is computed separately for each pair. With
both LJ powers and :math:`r_c=2^{1/6}\sigma_{ij}` this reproduces the
WCA potential. At a general cutoff ``truncate`` and ``shift`` give the
same forces and different reported energies.

For ``switch`` the potential is unchanged up to :math:`r_s`. Inside
the switching interval, define

.. math::

   t = \frac{r-r_s}{r_c-r_s}, \qquad
   S = 1-10t^3+15t^4-6t^5, \qquad
   S' = \frac{-30t^2(1-t)^2}{r_c-r_s}.

The first two derivatives of the switch vanish at both ends. With the
pointer from bead 1 to bead 2, the force on bead 1 is

.. math::

   \mathbf F_1 =
   \left[S(r) U'(r) + S'(r) U(r)\right]\frac{\mathbf r_{12}}{r}.

The second term can increase the attractive force in the switching
interval. A narrow interval increases the magnitude of :math:`S'`.
Check timestep convergence when changing the switching width.

Example with two different beads
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Download :download:`lj_cutoff.str </_static/lj_cutoff/lj_cutoff.str>`
and :download:`lj_cutoff.json </_static/lj_cutoff/lj_cutoff.json>`
into the same directory.

.. literalinclude:: /_static/lj_cutoff/lj_cutoff.str
   :language: text
   :caption: lj_cutoff.str

.. literalinclude:: /_static/lj_cutoff/lj_cutoff.json
   :language: json
   :caption: lj_cutoff.json

.. code-block:: console

   $ BD.py lj_cutoff.json

The nearest-image distance is 6.75 Å. The mixed diameter is 3 Å and
the mixed well depth is 0.5 kcal/mol. The switch runs from 6 to 7.5 Å,
so :math:`S=1/2` at the initial position. Compare the first energy in
``lj_cutoff.enr`` with the values below. To change to ``shift`` or
``truncate``, change ``method`` and remove ``switch_from``.

.. list-table::
   :header-rows: 1

   * - Method
     - Energy (kcal/mol)
     - Force on A along x (kcal/mol/Å)
   * - ``truncate``
     - −0.01529589
     - +0.01349074
   * - ``shift``
     - −0.00713744
     - +0.01349074
   * - ``switch``
     - −0.00764794
     - +0.02586523

To check the first frame from Python, set ``sample_dir`` to the
``pathlib.Path`` containing the example files.

.. testsetup::

   from pathlib import Path
   from pyBrown import bead
   sample_dir = Path(bead.__file__).resolve().parents[3] / "docs/source/_static/lj_cutoff"

.. testcode::

   import json
   import numpy as np
   from pyBrown.bead import compute_pointer_pbc_matrix
   from pyBrown.input import read_str_file
   from pyBrown.interactions import LJ_6_12_energy, LJ_6_12_force

   settings = json.loads((sample_dir / "lj_cutoff.json").read_text())
   a, b = read_str_file(sample_dir / settings["input_str_filename"])
   p = compute_pointer_pbc_matrix([a, b], settings["box_length"])[0, 1]
   cutoff = settings["lennard_jones_cutoff"]
   alpha = settings.get("lennard_jones_alpha", 4.)
   u = LJ_6_12_energy(a, b, p, alpha, lennard_jones_cutoff=cutoff)
   f = LJ_6_12_force(a, b, p, alpha, lennard_jones_cutoff=cutoff)
   np.testing.assert_allclose(u, -0.007647943437195388)
   np.testing.assert_allclose(f, [0.025865227699772324, 0., 0.])

The saved box retains the LJ evaluator. Start a fresh run to change
the cutoff, selected powers or prefactor. ``BD-restart.py`` rejects
such changes to a finite-range model before trimming the output files.

The cutoff acts on current displacements at every step, even when the
far-field mobility is reused. By default the pair scan takes quadratic
time. Enable :ref:`verlet` to reuse nearby pairs between steps. Neither
search adds a long-range energy correction.
