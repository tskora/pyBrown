.. _lj-gauss:

Lennard-Jones–Gauss
===================

Use ``lj_gauss`` to put a positive Gaussian barrier beyond the attractive
minimum of the 12–6 Lennard-Jones (LJ) potential. The example below gives
short-range attraction and longer-range repulsion (SALR). A smooth cutoff
brings the energy and force to zero before the attractive LJ tail returns.

.. only:: html

   .. image:: /_static/lj_gauss/profile.svg
      :alt: The example has a minimum at 1.113 pair diameters, a barrier at 1.629 and a smooth cutoff at 2.0. The dashed curve shows bare LJ.
      :width: 100%

Two-bead example
----------------

Save :download:`lj_gauss.json </_static/lj_gauss/lj_gauss.json>` and
:download:`lj_gauss.str </_static/lj_gauss/lj_gauss.str>` together and run
``BD.py lj_gauss.json``. The first entry in ``lj_gauss.enr`` should be
about 0.775792 kcal/mol. The parameters illustrate the shape of
the potential. Choose them for the system you are modeling.

.. literalinclude:: /_static/lj_gauss/lj_gauss.json
   :language: json

.. literalinclude:: /_static/lj_gauss/lj_gauss.str
   :language: text

The two LJ diameters are 8 and 12 Å, so the pair diameter is 10 Å.
The initial separation of 16 Å places this pair at the Gaussian center.
The **maximum of the sum** lies slightly farther out because the LJ term
still has a positive slope there.

.. list-table::
   :header-rows: 1
   :widths: 48 24 28

   * - Feature in this example
     - Distance (Å)
     - Energy (kcal/mol)
   * - Attractive minimum
     - 11.125
     - −0.946
   * - Gaussian center
     - 16.000
     - +0.776
   * - Repulsive maximum
     - 16.285
     - +0.787
   * - End of switch
     - 20.000
     - 0

The barrier measured from the bottom of the well is 1.733 kcal/mol.
Changing the height, width or center changes both extrema. A weak or
broad Gaussian can remove the positive maximum or the attractive well.

Parameters and units
--------------------

The ``lj_gauss`` object enables the entire potential in ``BD.py`` and
``BD-NAM.py``. It already contains both LJ powers. Leave
``lennard_jones_6``, ``lennard_jones_12`` and ``wca`` off, and omit
``colloid`` and the top-level ``lennard_jones_cutoff``.

The pair diameter :math:`\sigma_{ij}` is the sum of the two LJ radii
(half the ``2r`` entries in the :ref:`structure file <preparing-input>`).
The energy scale :math:`\epsilon_{ij}=\sqrt{\epsilon_i\epsilon_j}` uses
the two LJ energies in that file. A zero energy on either bead disables
the entire pair. Hydrodynamic radii determine hard-sphere contacts.

* ``height`` is the nonnegative amplitude :math:`H` of the Gaussian in
  units of :math:`\epsilon_{ij}`. Zero recovers the ordinary LJ potential.
* ``center`` is the position :math:`c` in units of :math:`\sigma_{ij}`.
  Choose :math:`c>2^{1/6}` to place it beyond the bare LJ minimum.
* ``width`` is the positive standard deviation :math:`w` in units of
  :math:`\sigma_{ij}`.
* ``cutoff`` is optional. Its ``unit`` applies only to the cutoff and
  switching distances. All three Gaussian parameters are required and
  stay in reduced units.

Energy and force
----------------

Write :math:`r` for the center distance, :math:`x=r/\sigma_{ij}` and
:math:`z=(x-c)/w`. The top-level ``lennard_jones_alpha`` prefactor
:math:`\alpha` defaults to 4 and scales only the LJ contribution.

.. math::

   G(r) = H\epsilon_{ij} \exp(-z^2/2),

.. math::

   U(r) = \alpha\epsilon_{ij}(x^{-12}-x^{-6}) + G(r).

The force on the first bead points along the vector from the first bead
to the second when the radial derivative is positive. For the unswitched
potential its signed magnitude is

.. math::

   U'(r) = \frac{\alpha\epsilon_{ij}}{r}(6x^{-6}-12x^{-12})
           - \frac{z G(r)}{w\sigma_{ij}}.

The Gaussian alone pulls the pair toward smaller separations on the
inner side of the barrier and pushes the beads apart on the outer side.
The total force vanishes at the extrema of the full energy.

Range and restarts
------------------

Without a cutoff, all nearest-image pairs with a mobile endpoint are
evaluated. At sufficiently large distance the Gaussian decays faster
than the attractive LJ tail. To keep a single outer repulsive barrier,
choose a switch that starts after the maximum and finishes while the
unswitched energy is still positive. Here that energy crosses zero again
at about :math:`2.095\sigma_{ij}`. The example switches from
:math:`1.8\sigma_{ij}` to :math:`2\sigma_{ij}`.

Use the :ref:`lj-cutoffs` methods ``truncate``, ``shift`` or ``switch``
inside ``lj_gauss.cutoff``. Each acts on the sum of the two terms.
For the switch the force uses :math:`(SU)'=SU'+S'U`. Both
``"unit": "sigma"`` and ``"unit": "angstrom"`` are supported.
A finite cutoff allows :ref:`verlet` with a separate buffer in Å.
A restart may change this buffer. Changing the potential, its LJ
prefactor or its cutoff requires a fresh run.

Python check
------------

The callbacks :func:`pyBrown.interactions.LJ_gauss_energy` and
:func:`pyBrown.interactions.LJ_gauss_force` take the inner dictionary.

.. testcode::

   import numpy as np
   from pyBrown.bead import Bead
   from pyBrown.interactions import LJ_gauss_energy, LJ_gauss_force

   a = Bead([-8., 0., 0.], 4., epsilon_LJ=1.)
   b = Bead([ 8., 0., 0.], 6., epsilon_LJ=1.)
   model = dict(height=1., center=1.6, width=.2,
                cutoff=dict(method="switch", unit="sigma",
                            switch_from=1.8, distance=2.))
   assert np.isclose(LJ_gauss_energy(a, b, b.r-a.r, model), 0.7757922756)
   assert LJ_gauss_force(a, b, [16., 0., 0.], model)[0] > 0.
   assert LJ_gauss_force(a, b, [17., 0., 0.], model)[0] < 0.
   assert LJ_gauss_energy(a, b, [20., 0., 0.], model) == 0.
