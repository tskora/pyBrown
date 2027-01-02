.. _colloid:

Colloidal spheres
=================

Use ``colloid`` to integrate a microscopic 12–6 Lennard-Jones potential
over two homogeneous solid spheres. Their radii may differ. The default
combines exact Hamaker attraction with the leading small-gap repulsion.
For the full volume integral at all separations, set ``repulsion`` to
``"exact"``. Both choices use analytical forces.

Two-sphere example
------------------

Download :download:`colloid.str </_static/colloid/colloid.str>` and
:download:`colloid.json </_static/colloid/colloid.json>` into one directory.
Run ``BD.py colloid.json`` there. The first energy in ``colloid.enr`` should
be approximately −0.517809 kcal/mol. The parameters illustrate the units
and are not fitted to a particular material.

.. literalinclude:: /_static/colloid/colloid.str
   :language: text

.. literalinclude:: /_static/colloid/colloid.json
   :language: json

The material radii :math:`R_i,R_j` are half the ``2r`` entries in the
:ref:`structure file <preparing-input>`, here 20 and 30 Å. The centers
are 52 Å apart, giving a surface gap :math:`h=2` Å. The separate
hydrodynamic radius ``a`` determines mobility and hard-sphere contacts.
The material radius is stored in ``Bead.hard_core_radius`` in Python.

Choosing the terms
------------------

The same JSON object works in ``BD.py`` and ``BD-NAM.py``. Omit ``colloid``
to disable the model. Leave ``wca``, ``lennard_jones_6`` and
``lennard_jones_12`` off and omit ``lennard_jones_cutoff``.

* ``hamaker`` is a positive effective Hamaker constant :math:`A` common
  to all pairs, in the chosen ``energy_unit``. For microscopic well depth
  :math:`\epsilon`, length :math:`\sigma` and uniform site number densities
  :math:`\rho_i,\rho_j`, the convention is
  :math:`A=4\pi^2\epsilon\rho_i\rho_j\sigma^6`. The two ``epsilon_LJ``
  values in the structure file and ``lennard_jones_alpha`` have no effect.
* ``sigma`` is the positive **microscopic** LJ length in Å, here 3.4 Å.
  It is independent of both sphere diameters. It is required for repulsion.
* ``attraction`` defaults to ``true``. Set it to ``false`` for repulsion alone.
* ``repulsion`` accepts ``"leading"`` (default), ``"exact"`` or ``"none"``.
  To use Hamaker attraction alone, specify
  ``"colloid": {"hamaker": 1.0, "repulsion": "none"}``.
  Keep at least one term enabled.

.. warning::

   Both material radii must be positive. The potential is singular at
   contact and requires :math:`h>0` at each force evaluation. An invalid
   gap raises an error. For hard spheres, choose contact radii and an
   overlap threshold that keep the material surfaces apart. Bonds may
   exclude hard-sphere checks while still contributing a colloidal pair.
   Check convergence with decreasing timestep, especially near contact.
   Pure Hamaker attraction needs a separate mechanism to maintain a
   minimum gap.

Energy and force
----------------

Let :math:`r` be the minimum-image center distance. Define

.. math::

   s=R_i+R_j,\quad d=R_i-R_j,\quad p=R_iR_j,\quad h=r-s,

.. math::

   X=h(r+s),\qquad Y=X+4p.

The exact integral of the attractive term is

.. math::

   U_6(r)=-\frac{A}{6}
     \left[\frac{2p}{X}+\frac{2p}{Y}+\ln\frac{X}{Y}\right],
   \qquad \frac{U_6'(r)}{r}=\frac{A}{6}\frac{(4p)^3}{X^2Y^2}.

The leading repulsion for :math:`h\ll\min(R_i,R_j)` is

.. math::

   U_{12}^{\mathrm{leading}}(r)=\frac{A\sigma^6}{1260}\frac{p}{s h^7},
   \qquad (U_{12}^{\mathrm{leading}})'(r)=-\frac{7}{h}U_{12}^{\mathrm{leading}}(r).

The approximation uses this expression at every active separation.
It decays as :math:`r^{-7}` far away. The exact repulsion decays as
:math:`r^{-12}`. For the example above, the leading term gives
0.114941 kcal/mol of repulsion, compared with 0.107475 kcal/mol for
the exact integral. These numbers refer to the repulsion alone.

The full repulsive integral also has a closed form. Define

.. math::

   G(t,q) = \frac{r^2-7rt+6t^2+30q}{(r-t)^7}
          + \frac{r^2+7rt+6t^2+30q}{(r+t)^7}.

Then

.. math::

   U_{12}^{\mathrm{exact}}(r) = \frac{A\sigma^6}{37800r}
   \left[G(s,p)-G(d,-p)\right].

For a vector :math:`\mathbf r_{ij}` from bead i to j, the force on i is
:math:`\mathbf F_i=U'(r)\mathbf r_{ij}/r`. A mobile partner receives
the opposite force. Pairs of two fixed beads are omitted.

The implementation avoids cancellation for distant spheres. It evaluates
the Hamaker bracket as an odd series in :math:`2p/(X+2p)` when that ratio
is small. For exact repulsion it uses an equivalent polynomial obtained
by applying the three-dimensional Laplacian three times, using
:math:`(\nabla^2)^3 r^{-6}=151200 r^{-12}`. At large distances the exact
terms approach :math:`-16 A p^3/(9r^6)` and :math:`16 A \sigma^6 p^3/(9r^{12})`.

These expressions follow R. Everaers and M. R. Ejtehadi,
`Phys. Rev. E 67, 041710 (2003) <https://doi.org/10.1103/PhysRevE.67.041710>`_,
Eqs. (16)–(19) in the `preprint <https://arxiv.org/abs/cond-mat/0306096>`_.
The model assumes smooth surfaces and includes no roughness correction.

Range and restarts
------------------

By default every eligible pair contributes through its nearest periodic
image. To limit the range, add a ``cutoff`` inside ``colloid``. For example,
the following settings retain the full potential to 65 Å and switch it
smoothly to zero at 75 Å.

.. code-block:: json

   {
       "colloid": {
           "hamaker": 1.0,
           "sigma": 3.4,
           "repulsion": "exact",
           "cutoff": {
               "method": "switch", "unit": "angstrom",
               "switch_from": 65.0, "distance": 75.0
           }
       },
       "verlet_skin": 2.0
   }

The :ref:`cutoff methods <lj-cutoffs>` ``truncate``, ``shift`` and ``switch``
apply to the sum of the enabled terms. All cutoff distances are measured
**center to center in Å**. The cutoff must exceed :math:`R_i+R_j` for
every interacting pair. Keep it at or below half the box length to avoid
multiple images in range. A finite cutoff enables optional :ref:`verlet`.
An untruncated force still visits all pairs when the overlap checker uses
a list. A restart can change the skin. Start a fresh run to change the
potential or its cutoff.

Python check
------------

The pair callbacks :func:`pyBrown.interactions.colloid_energy` and
:func:`pyBrown.interactions.colloid_force` take the inner dictionary.

.. testcode::

   import numpy as np
   from pyBrown.bead import Bead
   from pyBrown.interactions import colloid_energy, colloid_force

   a, b = Bead([-26., 0., 0.], 20.), Bead([26., 0., 0.], 30.)
   p = b.r - a.r
   model = dict(hamaker=1., sigma=3.4)
   assert np.isclose(colloid_energy(a, b, p, model), -0.5178089327013928)
   rep = dict(model, attraction=False, repulsion="exact")
   assert np.isclose(colloid_energy(a, b, p, rep), 0.1074745645179291)
   assert colloid_force(a, b, p, rep)[0] < 0.
