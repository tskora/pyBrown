.. _beenakker:

Periodic RPY with Beenakker summation
-------------------------------------

Use ``"hydrodynamics": "rpy_beenakker"`` for the periodic Rotne–Prager–Yamakawa
(RPY) mobility in a cubic box. Choose ``"rpy_beenakker_lub"`` to add the
Jeffrey–Onishi lubrication correction to the far-field resistance. Both modes
support unequal hydrodynamic radii. Existing ``rpy_smith`` and ``rpy_smith_lub``
inputs keep the BD_BOX convention.

If upgrading from an older build, rebuild and reinstall ``libpyBrown``
with the Python modules (see :ref:`installation`). A missing
``RPY_Beenakker_M_matrix`` symbol indicates that Python loaded an old library.

Run a two-sphere example
^^^^^^^^^^^^^^^^^^^^^^^^^

Save :download:`pair.str </_static/beenakker/pair.str>` and either
:download:`beenakker.json </_static/beenakker/beenakker.json>` or
:download:`beenakker_lub.json </_static/beenakker/beenakker_lub.json>`
in the same directory. The spheres have radius 51 Å and start 150 Å apart.

.. literalinclude:: /_static/beenakker/pair.str
   :language: text
   :caption: pair.str

The first input uses the default Ermak scheme and Ewald parameters.

.. literalinclude:: /_static/beenakker/beenakker.json
   :language: json
   :caption: beenakker.json

.. code-block:: console

   $ BD.py beenakker.json

The second input evaluates the far field, lubrication correction and noise
factor at every step. Midpoint accounts for the configuration-dependent
stochastic drift. The choice of ``lubrication_cutoff`` here is an example.
The default is 1.

.. literalinclude:: /_static/beenakker/beenakker_lub.json
   :language: json
   :caption: beenakker_lub.json

.. code-block:: console

   $ BD.py beenakker_lub.json

Each run writes 100 XYZ frames to its own file. These short runs check
installation and input handling. Production runs require time-step and
sampling checks.

.. warning::

   Lubrication requires a positive surface gap. Use the existing input
   spelling ``overlap_treshold``. In the example, unbonded mobile spheres
   must stay more than 0.001 Å apart at their surfaces. The regularized RPY
   formula for overlapping spheres applies only to the far field.

Ewald parameters
^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 26 15 59

   * - Input key
     - Default
     - Meaning
   * - ``ewald_alpha``
     - :math:`\sqrt{\pi}`
     - Positive dimensionless splitting parameter. In Beenakker's notation
       :math:`\xi=\alpha/L`, where :math:`L` is ``box_length``.
   * - ``ewald_real``
     - 3
     - Maximum absolute integer index :math:`m` along each real-space axis.
   * - ``ewald_imag``
     - 3
     - Maximum absolute integer index :math:`n` along each reciprocal-space axis.

The sums cover :math:`(2m+1)^3` real-space cells and :math:`(2n+1)^3-1`
nonzero wave vectors. Smith uses the sum of absolute indices as the cutoff,
so identical numbers select different lattices. Explicit zeros are honored.
With both cutoffs zero, only the central real-space terms and self correction
remain. Omit these keys to use the Beenakker defaults.

Check convergence on a fixed configuration before changing the cutoffs.
Increasing :math:`\alpha` accelerates the real-space sum and slows the
reciprocal sum. Increase each cutoff separately and check the mobility
components relevant to your observable. Changing ``diff_freq`` controls how
often the matrix is rebuilt, independently of the accuracy of each sum.

Check the mobility
^^^^^^^^^^^^^^^^^^

The Python function :func:`pyBrown.diffusion.RPY_Beenakker_M_matrix` returns a
:math:`3N\times3N` mobility at unit viscosity. The following check uses the
structure above and normalizes by :math:`\mu_0=1/(6\pi\eta a)`. It prints
the self mobility and the longitudinal response to equal and opposite forces
in units of :math:`\mu_0`, before lubrication.

.. code-block:: python

   import numpy as np
   from pyBrown.bead import compute_pointer_pbc_matrix
   from pyBrown.diffusion import RPY_Beenakker_M_matrix
   from pyBrown.input import read_str_file

   beads = read_str_file("pair.str")
   L = 750.0
   p = compute_pointer_pbc_matrix(beads, L)
   for cutoff in (1, 2, 3, 4):
       M = RPY_Beenakker_M_matrix(beads, p, L, np.sqrt(np.pi), cutoff, cutoff)
       M *= 6 * np.pi * beads[0].a
       print(cutoff, f"{M[0, 0]:.10f}", f"{M[0, 0] - M[0, 3]:.10f}")

Expected output for this pair only

.. code-block:: text

   1 0.8083026774 0.5166415954
   2 0.8083808611 0.5166506505
   3 0.8083808611 0.5166506505
   4 0.8083808611 0.5166506505

Physical convention
^^^^^^^^^^^^^^^^^^^

The implementation follows `C. W. J. Beenakker, J. Chem. Phys. 85,
1581–1582 (1986) <https://doi.org/10.1063/1.451199>`_, Eqs. (4)–(6),
with the unequal-radius prescription on p. 1582. Equation (1) assumes zero
net force in the cell. The implementation always omits :math:`\mathbf{k}=0`.
For a nonzero net force this amounts to adopting a compensating background.
Use the same flow convention when comparing absolute mobilities.
