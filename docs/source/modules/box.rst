Box
===

.. automodule:: pyBrown.box
   :members:
   :undoc-members:

.. _integration-details:

How a step is computed
----------------------

These methods describe the implementation. Use :meth:`pyBrown.box.Box.propagate`
to run a complete step. Calling a single helper can leave the positions,
geometry and stored matrices at different stages of the algorithm.

Geometry and forces
^^^^^^^^^^^^^^^^^^^

.. automethod:: pyBrown.box.Box._refresh_box

.. automethod:: pyBrown.box.Box._hydrodynamic_geometry_needed

.. automethod:: pyBrown.box.Box._compute_forces

Diffusion and thermal noise
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automethod:: pyBrown.box.Box._compute_Dff_matrix

.. automethod:: pyBrown.box.Box._compute_Dtot_matrix

.. automethod:: pyBrown.box.Box._cholesky_from_resistance

.. automethod:: pyBrown.box.Box._decompose_D_matrix

Propagation and hard spheres
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automethod:: pyBrown.box.Box._ermak_step

.. automethod:: pyBrown.box.Box._midpoint_step

.. automethod:: pyBrown.box.Box._midpoint_corrections

.. automethod:: pyBrown.box.Box._solve_midpoint_resistance

.. automethod:: pyBrown.box.Box._reflected_step

Restart consistency
^^^^^^^^^^^^^^^^^^^

.. automethod:: pyBrown.box.Box.__setstate__
