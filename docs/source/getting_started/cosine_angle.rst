.. _cosine-angle:

Cosine angles
-------------

To restrain the angle between two bonds, use the BD_BOX form
``angle cos i j k theta0 K`` in the :ref:`structure file <preparing-input>`.
The center bead ``j`` is the vertex. Use three distinct bead IDs.
The target ``theta0`` is an **angle in degrees** between 0 and 180.
The coefficient ``K`` has units of energy. No JSON switch is required.

.. math::

   U = \frac{K}{2}\left(\cos\theta-\cos\theta_0\right)^2.

.. important::

   Earlier versions treated ``angle cos`` as a harmonic angle. To reproduce
   that behavior in a fresh run, change the record to ``angle angle``.
   Existing checkpoints keep the potential that was stored at the time
   of saving. Start from the structure file to activate the cosine form.

Choosing the coefficient
^^^^^^^^^^^^^^^^^^^^^^^^^

For a small deviation :math:`\Delta\theta` in radians, the local
curvature is :math:`K\sin^2\theta_0`. To match a harmonic angular
stiffness :math:`k_\theta` at an interior minimum, use

.. math::

   K = \frac{k_\theta}{\sin^2\theta_0}.

For example, at 60° a cosine coefficient of 4 kcal/mol gives the same
local curvature as a harmonic stiffness of 3 kcal/mol/rad². Larger
deviations sample different energy profiles.

At 0° and 180° the curvature vanishes. The leading energy term is
:math:`K(\Delta\theta)^4/8`. This matters when modeling a straight chain.
No finite rescaling gives a nonzero harmonic stiffness at either endpoint.

Three-bead example
^^^^^^^^^^^^^^^^^^

Download :download:`bend.str </_static/cosine_angle/bend.str>` and
:download:`bend.json </_static/cosine_angle/bend.json>` into one directory.

.. literalinclude:: /_static/cosine_angle/bend.str
   :language: text
   :caption: bend.str

.. literalinclude:: /_static/cosine_angle/bend.json
   :language: json
   :caption: bend.json

.. code-block:: console

   $ BD.py bend.json

The first bond crosses the periodic boundary. The minimum-image vectors
from bead 2 to its neighbors are :math:`(3,0,0)` and :math:`(0,4,0)` Å.
Both springs are at equilibrium. The initial angle is 90° and the target
is 60°, so the first energy in ``bend.enr`` is
:math:`4(0-1/2)^2/2=0.5` kcal/mol. The run writes 100 frames to ``bend.xyz``.

Forces and Python API
^^^^^^^^^^^^^^^^^^^^^

Let :math:`u` and :math:`v` point from the vertex to beads 1 and 3,
respectively, normalized to unit length. With :math:`c=u\cdot v` and
:math:`s=K(c-\cos\theta_0)`, the Cartesian forces are

.. math::

   F_1 &= -s (v-cu)/r_{12},\\
   F_3 &= -s (u-cv)/r_{23},\\
   F_2 &= -(F_1+F_3).

These expressions stay finite for a straight chain. A bond of zero
length leaves the angle undefined and raises ``ValueError``. A triplet
with at least one mobile bead contributes its full energy. The integrator
applies forces only to mobile beads.

Set ``sample_dir`` to a ``pathlib.Path`` pointing to the example files.
Pass consecutive vectors, from 1 to 2 and from 2 to 3, to
:func:`pyBrown.interactions.cosine_angle_energy` and
:func:`pyBrown.interactions.cosine_angle_force`.

.. testsetup::

   from pathlib import Path
   from pyBrown import bead
   sample_dir = Path(bead.__file__).resolve().parents[3] / "docs/source/_static/cosine_angle"

.. testcode::

   import json
   import numpy as np
   from pyBrown.bead import compute_pointer_pbc_matrix
   from pyBrown.input import read_str_file
   from pyBrown.interactions import cosine_angle_energy, cosine_angle_force

   settings = json.loads((sample_dir / "bend.json").read_text())
   beads = read_str_file(sample_dir / settings["input_str_filename"])
   rij = compute_pointer_pbc_matrix(beads, settings["box_length"])
   vectors = (rij[0, 1], rij[1, 2])
   np.testing.assert_allclose(cosine_angle_energy(*beads, *vectors), 0.5)
   force = cosine_angle_force(*beads, *vectors).reshape(3, 3)
   np.testing.assert_allclose(force, [[0, 2/3, 0], [-1/2, -2/3, 0], [1/2, 0, 0]])

For a model constructed in Python, call
:meth:`pyBrown.bead.Bead.add_cosine_angle` on the first bead before
creating the box. Repeated cosine terms add. A harmonic term on the
same ordered triplet contributes independently. Define any bond springs
separately.
