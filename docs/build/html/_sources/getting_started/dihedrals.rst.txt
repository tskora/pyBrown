.. _dihedrals:

Harmonic and periodic dihedrals
-------------------------------

A ``dihe`` record defines a torsion for four **ordered** bead IDs.
The middle pair defines the axis of rotation. The record takes effect
as soon as :func:`pyBrown.input.read_str_file` reads the structure and
:func:`pyBrown.interactions.set_interactions` builds the evaluators.
No JSON switch is required.

.. important::

   Older versions ignored ``dihe`` records. Check existing structure files
   before reusing them. A restart restores its saved topology. Start from
   the updated structure to introduce torsions into a model.

Run a four-bead chain
^^^^^^^^^^^^^^^^^^^^^

Save :download:`chain.str </_static/dihedrals/chain.str>` and
:download:`torsion.json </_static/dihedrals/torsion.json>` in the same
directory. The example uses Å, ps and kcal/mol.

.. literalinclude:: /_static/dihedrals/chain.str
   :language: text
   :caption: chain.str

.. literalinclude:: /_static/dihedrals/torsion.json
   :language: json
   :caption: torsion.json

.. code-block:: console

   $ BD.py torsion.json

The central bond crosses the periodic boundary. Its minimum-image vector
is :math:`(4,0,0)` Å, and the initial dihedral is :math:`+90^\circ`.
The bonds, planar angles and harmonic torsion start at their minima.
The periodic terms contribute 0.6 and 0.2 kcal/mol. The first energy in
``torsion.enr`` should therefore be **0.8 kcal/mol** up to roundoff.
The short run writes 100 frames to ``torsion.xyz``.

Choosing a torsion
^^^^^^^^^^^^^^^^^^

Use four distinct IDs. Specify each term once. The same quartet can carry
several Fourier components and a harmonic restraint. Their energies and
forces add. Define any desired bonds and planar angles separately.
Torsions leave hard-sphere exclusions and Lennard-Jones pair weights
unchanged.

Harmonic restraint
""""""""""""""""""

.. code-block:: text

   dihe angle i j k l phi0 K

The equilibrium value ``phi0`` is in degrees. The stiffness ``K`` is in
the selected energy unit per radian squared. The displacement is the
shortest signed angular difference in radians.

.. math::

   \Delta\phi &= \operatorname{wrap}_{[-\pi,\pi)}(\phi-\phi_0),\\
   U &= \tfrac12 K\,\Delta\phi^2.

For example, :math:`179^\circ` and :math:`-179^\circ` differ by only
:math:`2^\circ`. Exactly opposite the target, the energy has a cusp.
The force uses the :math:`-\pi` branch there.

Periodic terms
""""""""""""""

.. code-block:: text

   dihe cos      i j k l K n sign
   dihe periodic i j k l K n delta

Both forms use an amplitude ``K`` in the selected energy unit and a
positive integer multiplicity ``n``. With angles converted to radians,

.. math::

   U = K [1 + \cos(n\phi - \delta)].

* The BD_BOX form ``dihe cos`` takes :math:`\cos\delta` as its final
  field. Use ``+1`` for a phase of 0° and ``-1`` for 180°.
* The pyBrown extension ``dihe periodic`` takes ``delta`` directly in
  degrees. For example, ``dihe periodic 1 2 3 4 0.6 3 180`` is
  equivalent to ``dihe cos 1 2 3 4 0.6 3 -1``.

The phase sets the position of the cosine wave. For positive ``K``,
minima occur at :math:`n\phi-\delta=(2m+1)\pi` for integer :math:`m`.

Geometry and forces
^^^^^^^^^^^^^^^^^^^

Let :math:`a,b,c` be the three consecutive minimum-image vectors from
:math:`i` to :math:`j`, :math:`j` to :math:`k` and :math:`k` to :math:`l`.
Use bonds short enough to identify each image unambiguously.
With :math:`n_1=a\times b` and :math:`n_2=b\times c`, the signed angle is

.. math::

   \phi = \operatorname{atan2}\!\left(
       \hat b\cdot(n_1\times n_2),\, n_1\cdot n_2\right).

Cis is zero. Positive angles follow the right-hand rule about :math:`b`.
A zero-length bond or collinear triple leaves one plane undefined and
raises ``ValueError``. Nearly collinear triples can produce large forces.

:func:`pyBrown.interactions.dihedral_force` uses the analytic derivative
:math:`F_s=-(\partial U/\partial\phi)\nabla_{r_s}\phi` for each bead
:math:`s`. A mixed quartet contributes its full energy and only the
forces on its mobile beads. A fully fixed quartet is skipped.

Check the initial configuration in Python
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``sample_dir`` to a ``pathlib.Path`` pointing to the example files.
The following check uses the same topology and pair vectors as the driver.

.. testsetup::

   from pathlib import Path
   from pyBrown import bead
   sample_dir = Path(bead.__file__).resolve().parents[3] / "docs/source/_static/dihedrals"

.. testcode::

   import json
   import numpy as np
   from pyBrown.bead import compute_pointer_pbc_matrix, dihedral_pbc
   from pyBrown.input import read_str_file
   from pyBrown.interactions import dihedral_energy, dihedral_force

   settings = json.loads((sample_dir / "torsion.json").read_text())
   beads = read_str_file(sample_dir / settings["input_str_filename"])
   rij = compute_pointer_pbc_matrix(beads, settings["box_length"])
   vectors = (rij[0, 1], rij[1, 2], rij[2, 3])
   np.testing.assert_allclose(vectors[1], [4., 0., 0.])
   np.testing.assert_allclose(dihedral_pbc(*vectors), 90.)
   np.testing.assert_allclose(dihedral_energy(*beads, *vectors), 0.8)
   forces = dihedral_force(*beads, *vectors).reshape(4, 3)
   np.testing.assert_allclose(forces.sum(axis=0), 0., atol=1e-14)

To specify terms directly in Python, call
:meth:`pyBrown.bead.Bead.add_dihedral` on the first bead before creating
the box. For a custom function see :ref:`custom-potentials`.
