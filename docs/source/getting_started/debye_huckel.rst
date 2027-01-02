.. _debye-huckel:

Debye–Hückel electrostatics
===========================

Use ``debye_huckel`` to add a screened Coulomb interaction between point
charges at the bead centers. It works on its own or together with
:ref:`wca`, ordinary LJ, :ref:`lj-gauss` or :ref:`colloid`. The contributions
add in both the energy and the force. Omitting ``debye_huckel`` leaves the
built-in electrostatic interaction off, even for charged beads.

Enabling the interaction
------------------------

In ``BD.py`` or ``BD-NAM.py``, add this object to the JSON input for
a relative permittivity of 78.5 and a Debye length of 8 Å.

.. code-block:: json

   {
       "debye_huckel": {
           "relative_permittivity": 78.5,
           "debye_length": 8.0
       }
   }

Use the existing ``q`` field in each :ref:`structure file <preparing-input>`
record. In ``sub label id x y z a q 2r epsilon mass``, the number just
after the hydrodynamic radius is the signed charge in units of the
elementary charge :math:`e`. Fractional charges are allowed. A bead with
zero LJ energy can still participate in electrostatics.

* ``relative_permittivity`` is the positive, dimensionless dielectric
  constant of the medium.
* Give exactly one of ``debye_length`` (positive, in Å) and ``kappa``
  (nonnegative, in inverse Å). For the example,
  ``"kappa": 0.125`` is equivalent to ``"debye_length": 8.0``.
  The input values set the screening directly. Changing ``T`` or viscosity
  leaves them unchanged.
* ``cutoff`` is optional and applies only to electrostatics. Set the
  top-level ``energy_unit`` to ``"joule"`` (default), ``"kcal/mol"`` or ``"eV"``
  for all interactions in a run.

Energy and force
----------------

Let :math:`z_i,z_j` be the two numbers from the charge fields, :math:`r`
the center distance in Å, :math:`\epsilon_r` the relative permittivity
and :math:`\kappa=1/\lambda_D` the inverse Debye length. Before cutoff
modifications, the pair energy in joules is

.. math::

   U(r) = C\,\frac{z_i z_j}{\epsilon_r}\,\frac{\exp(-\kappa r)}{r},
   \qquad C=\frac{10^{10}e^2}{4\pi\epsilon_0}.

The factor :math:`10^{10}` converts the SI prefactor to J Å. pyBrown
uses the elementary charge and vacuum permittivity from SciPy and the
same unit conversions as the propagator. For a minimum-image vector
:math:`\mathbf r_{ij}` from bead i to bead j the force on i is

.. math::

   \mathbf F_i=-\frac{U(r)(1+\kappa r)}{r^2}\,\mathbf r_{ij}.

Like charges repel and opposite charges attract. The force on a mobile
partner is equal and opposite. Pairs of two fixed beads and pairs with
a neutral endpoint make no contribution. As for LJ, a bond does not
exclude a pair from this interaction.

.. warning::

   This model uses center distances and point charges. Oppositely charged
   beads need a mechanism to prevent collapse, such as a repulsive core or
   hard-sphere checks. Coincident charged centers raise an error.
   Check the timestep for convergence near strong attractions.

A runnable WCA example
----------------------

Save :download:`debye_huckel.str </_static/debye_huckel/debye_huckel.str>`
and :download:`debye_huckel.json </_static/debye_huckel/debye_huckel.json>`
in one directory and run ``BD.py debye_huckel.json``.

.. literalinclude:: /_static/debye_huckel/debye_huckel.str
   :language: text

.. literalinclude:: /_static/debye_huckel/debye_huckel.json
   :language: json

The initial separation is 10 Å. At this distance the WCA energy is
+0.200000 kcal/mol. The charges :math:`+2e` and :math:`-e` give an
electrostatic energy of approximately −0.242389 kcal/mol. The first
energy in ``debye_huckel.enr`` should therefore be −0.042389 kcal/mol.
The force on bead A still points away from B at this separation because
the WCA repulsion has a steeper slope.

Cutoff, periodicity and restarts
--------------------------------

The example keeps the full screened interaction through 40 Å and
smoothly switches it off by 48 Å. The cutoff accepts the
:ref:`lj-cutoffs` methods ``truncate``, ``shift`` and ``switch``, with
``"unit": "angstrom"``. The ``shift`` method subtracts the potential at
the cutoff. The ``switch`` method applies the derivative of the full
product :math:`S(r)U(r)`. A separate LJ or WCA cutoff has no effect
on this term.

All distances use the nearest periodic image. With no cutoff every
eligible pair contributes once. The limit ``"kappa": 0`` gives the bare
Coulomb potential of that image. No electrostatic Ewald sum is performed.
The hydrodynamic Ewald settings are independent. Check sensitivity to
box length and cutoff, particularly when screening is weak. Keep a
finite cutoff at or below half the box length.

With a finite cutoff and positive :ref:`verlet_skin <verlet>`, charged
sites have their own neighbor list. An untruncated electrostatic term
still scans all pairs when another force uses a list. A restart can
change the skin. Use a fresh run to change the electrostatic model,
cutoff or energy unit. Checkpoints written before charge storage was
introduced restore beads as neutral.

Python check
------------

The callbacks :func:`pyBrown.interactions.debye_huckel_energy` and
:func:`pyBrown.interactions.debye_huckel_force` accept the inner
dictionary and default to joules and joules per Å.

.. testcode::

   import numpy as np
   from pyBrown.bead import Bead
   from pyBrown.interactions import debye_huckel_energy, debye_huckel_force

   a = Bead([-5., 0., 0.], 4.5, charge=2.)
   b = Bead([ 5., 0., 0.], 4.5, charge=-1.)
   p = b.r - a.r
   model = dict(relative_permittivity=78.5, debye_length=8.)
   u = debye_huckel_energy(a, b, p, model, "kcal/mol")
   f = debye_huckel_force(a, b, p, model, "kcal/mol")
   assert np.isclose(u, -0.24238926)
   assert np.allclose(f, [0.05453758, 0., 0.])
