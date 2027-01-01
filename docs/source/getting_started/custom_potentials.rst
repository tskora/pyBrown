.. _custom-potentials:

Custom potentials
-----------------

Set ``custom_interactions`` to ``true`` and provide a trusted Python module
in ``custom_interactions_filename``. Provide the additional keyword
arguments shared by the callbacks in ``auxiliary_custom_interactions_keywords``.
The loader imports the module, so its top-level code runs during setup.

Naming and return values
************************

For each interaction, define matching functions ending in ``_force``
and ``_energy``. Keep the same arguments for both. The energy function
returns a scalar in the configured energy unit. Forces use that unit
per Å. The supported combinations are listed below.

.. list-table::
   :header-rows: 1
   :widths: 32 36 32

   * - Example force name
     - Positional arguments
     - Force result
   * - ``field_1B_force``
     - ``bead1``
     - Three components on bead 1
   * - ``pair_2B_force``
     - ``bead1, bead2, pointer``
     - Three components on bead 1
   * - ``spring_bonded_2B_force``
     - ``bead1, bead2, pointer``
     - Three components on bead 1
   * - ``bend_bonded_3B_force``
     - ``bead1, bead2, bead3, pointer12, pointer23``
     - Nine components in bead order
   * - ``twist_bonded_4B_force``
     - ``bead1, bead2, bead3, bead4, pointer12, pointer23, pointer34``
     - Twelve components in bead order

A pair vector points from bead 1 to bead 2. The integrator assigns
the opposite force to bead 2 when it is mobile. Angle vectors point
from bead 1 to bead 2 and from bead 2 to bead 3. See
:meth:`pyBrown.interactions.Interactions.compute_forces_and_energy`
for the accumulation rules.

A bonded three-body callback runs on triplets defined by ``angle angle``
or ``angle cos``. A triplet shared by the two forms gets one custom
contribution in addition to the built-in terms. Harmonic parameters
live in ``bead1.angled_how`` and cosine terms in ``bead1.cosine_angles``.

A bonded four-body callback receives three consecutive minimum-image
vectors. It runs once per ordered quartet listed in the :ref:`dihedrals`
records, even when several terms share that quartet. The callback adds to
the built-in potential. To supply only a custom potential, register the
quartet with a zero coefficient, for example ``dihe angle 1 2 3 4 0 0``.
The torsion geometry must still be defined. Only mobile beads receive
forces and terms with four fixed beads are skipped.

Example
*******

The following example defines a single-particle harmonic field. Both
callbacks receive ``k`` in energy per Å². Save them in ``trap.py``.

.. testcode::

   import numpy as np

   def trap_1B_force(bead1, k):
       return -k * bead1.r

   def trap_1B_energy(bead1, k):
       return 0.5 * k * np.dot(bead1.r, bead1.r)

Use these settings alongside the other required keys from
:ref:`preparing-input`.

.. code-block:: json

   {
       "custom_interactions": true,
       "custom_interactions_filename": "./trap.py",
       "auxiliary_custom_interactions_keywords": {"k": 0.1},
       "energy_unit": "kcal/mol"
   }

Check the sign and units on a bead 2 Å from the origin.

.. testcode::

   from pyBrown.bead import Bead

   bead = Bead([2., 0., 0.], 0.5)
   np.testing.assert_allclose(trap_1B_force(bead, k=0.1), [-0.2, 0., 0.])
   np.testing.assert_allclose(trap_1B_energy(bead, k=0.1), 0.2)

The field uses the stored, periodically wrapped coordinates. A bead
crossing the box boundary can therefore experience a discontinuous
change of force.
