.. _wca:

Weeks–Chandler–Andersen repulsion
---------------------------------

Set ``"wca": true`` in the JSON file to retain the repulsive branch of
the Lennard-Jones (LJ) potential. Both ``BD.py`` and ``BD-NAM.py`` accept
this option. Leave ``lennard_jones_6`` and ``lennard_jones_12`` off.
WCA includes both powers, so either additional term is an input error.
Omit ``lennard_jones_cutoff`` with WCA. To retain part of the attractive
tail, use :ref:`lj-cutoffs` with both LJ switches instead.

Pair parameters and cutoff
^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``sub`` record in the :ref:`structure file <preparing-input>` gives
the LJ **diameter** :math:`\sigma_i` and well depth :math:`\epsilon_i`
after the charge. For a pair of different beads, pyBrown uses

.. math::

   \sigma_{ij}=\frac{\sigma_i+\sigma_j}{2}, \qquad
   \epsilon_{ij}=\sqrt{\epsilon_i\epsilon_j}, \qquad
   r_{c,ij}=2^{1/6}\sigma_{ij}.

The cutoff follows the LJ minimum for each pair. With
:math:`\alpha` set by ``lennard_jones_alpha``, the energy is

.. math::

   U(r) =
   \begin{cases}
     \alpha\epsilon_{ij}\left[(\sigma_{ij}/r)^6-\tfrac12\right]^2,
       & r < r_{c,ij},\\
     0, & r \ge r_{c,ij}.
   \end{cases}

Below the cutoff, the force is the usual LJ force and the energy is
shifted up by :math:`\alpha\epsilon_{ij}/4`. Both reach zero continuously
at the cutoff. The default :math:`\alpha=4` gives
:math:`U(\sigma_{ij})=\epsilon_{ij}`. Use finite, nonnegative diameters
and well depths and a positive prefactor. A bead with zero well depth
contributes no WCA interaction. Coincident centers of an interacting
pair raise an error.

The displacement uses the nearest periodic image. Keep the largest
interacting cutoff at or below half the box length so a pair cannot
interact through two images. As for LJ, a bond does not suppress WCA.
Each mobile–mobile or mobile–fixed pair contributes once. Pairs of two
fixed beads are omitted.

.. important::

   ``check_overlaps`` defaults to ``true``. It enforces hard contacts
   using the **hydrodynamic** radii :math:`a_i`. WCA uses the LJ radii
   independently. For a purely soft model use ``check_overlaps`` set to
   ``false`` and check timestep convergence because the repulsion rises
   steeply at short distances. With lubrication, keep the hydrodynamic
   surfaces separated. WCA alone cannot guarantee a positive gap.

Two beads across a periodic boundary
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Download :download:`wca.str </_static/wca/wca.str>` and
:download:`wca.json </_static/wca/wca.json>` into the same directory.

.. literalinclude:: /_static/wca/wca.str
   :language: text
   :caption: wca.str

.. literalinclude:: /_static/wca/wca.json
   :language: json
   :caption: wca.json

.. code-block:: console

   $ BD.py wca.json

In a 20 Å cell the first center is 3 Å to the left of the nearest
image of the second. The LJ diameters are 2 Å and 4 Å, giving
:math:`\sigma_{ij}=3` Å and :math:`r_{c,ij}\simeq 3.3674` Å.
The well depths give :math:`\epsilon_{ij}=0.5` kcal/mol. The first
energy in ``wca.enr`` is therefore 0.5 kcal/mol. Bead A feels a force
of −4 kcal/mol/Å along x and bead B feels the opposite force.

To resume a WCA simulation, keep the saved pair law and prefactor.
Start from a structure file to change either one. ``BD-restart.py``
rejects incompatible patches before trimming the trajectory.

Checking a single pair in Python
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``sample_dir`` to a ``pathlib.Path`` containing the two input files.
:func:`pyBrown.interactions.WCA_force` returns the force on the first bead.
:func:`pyBrown.interactions.WCA_energy` returns the shifted energy.

.. testsetup::

   from pathlib import Path
   from pyBrown import bead
   sample_dir = Path(bead.__file__).resolve().parents[3] / "docs/source/_static/wca"

.. testcode::

   import json
   import numpy as np
   from pyBrown.bead import compute_pointer_pbc_matrix
   from pyBrown.input import read_str_file
   from pyBrown.interactions import WCA_energy, WCA_force

   settings = json.loads((sample_dir / "wca.json").read_text())
   a, b = read_str_file(sample_dir / settings["input_str_filename"])
   p = compute_pointer_pbc_matrix([a, b], settings["box_length"])[0, 1]
   np.testing.assert_array_equal(p, [3., 0., 0.])
   np.testing.assert_allclose(WCA_energy(a, b, p), 0.5)
   np.testing.assert_allclose(WCA_force(a, b, p), [-4., 0., 0.])
   rc = 2.**(1/6) * (a.hard_core_radius + b.hard_core_radius)
   assert WCA_energy(a, b, [rc, 0., 0.]) == 0.
   np.testing.assert_array_equal(WCA_force(a, b, [rc, 0., 0.]), 0.)

By default pyBrown scans squared distances in blocks of the displacement
matrices. The scan scales quadratically with the number of beads. To reuse
a smaller set of nearby pairs, enable :ref:`verlet`. Both searches apply
the WCA cutoff at every step.

.. rubric:: Reference

J. D. Weeks, D. Chandler and H. C. Andersen, *J. Chem. Phys.* **54**,
5237 (1971), `doi:10.1063/1.1674820 <https://doi.org/10.1063/1.1674820>`_.
