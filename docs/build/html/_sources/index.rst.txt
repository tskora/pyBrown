pyBrown
========

    *These motions were such as to satisfy me ... that they arose neither from currents in the fluid, nor from its gradual evaporation, but belonged to the particle itself*
    - `Robert Brown <https://en.wikipedia.org/wiki/Robert_Brown_(botanist,_born_1773)>`_

.. rubric:: Overview

``pyBrown`` simulates the Brownian and Stokesian dynamics of spherical
particles in a periodic cell. Python controls propagation, interactions
and reactions. C routines compute pair geometry, contact events and
hydrodynamic matrices.

* For a first simulation, follow :ref:`preparing-input` and
  :ref:`running-simulation`. The :ref:`beenakker` guide includes runnable inputs.
* To limit the range of pair forces, see :ref:`lj-cutoffs`.
* To add a repulsive barrier beyond the attractive LJ well, see
  :ref:`lj-gauss` and its example with a smooth cutoff.
* To add screened electrostatics to a model, see :ref:`debye-huckel`.
* For solid spheres, see :ref:`colloid` for Hamaker attraction and
  volume-integrated repulsion.
* To reuse nearby pairs for hard spheres or finite-range forces, see :ref:`verlet`.
* For short-range repulsion, try the two-bead example in :ref:`wca`.
* To model a flexible chain, try the examples in :ref:`cosine-angle` and
  :ref:`dihedrals`.
* To use the Python API, start with :meth:`pyBrown.box.Box.propagate`
  and its two-sphere example.
* For details of the algorithm, see :ref:`integration-details`,
  :ref:`sphere-reflections` and the :ref:`native-kernels`.

.. rubric:: Quickstart

Run the build from the repository root. Replace ``DIR`` with the
installation prefix and ``LAPACK_LIBS`` with the linker flags for
your LAPACK installation, for example ``"-llapack"``.

.. code-block:: console

   $ ./configure --prefix=DIR --with-lapack=LAPACK_LIBS
   $ make
   $ make install
   $ python -m pip install -r requirements.txt
   $ make -C src/bdsim/tests test

See :ref:`installation` for build options. Once the driver and library
are on your search paths, prepare the ``.str`` and ``.json`` inputs as
described in :ref:`preparing-input`. Run the driver with the JSON file.

.. code-block:: console

   $ BD.py inp.json

If the run wrote a checkpoint, keep its matching trajectory and any
energy output. Resume from that checkpoint as described in
:ref:`running-simulation`.

.. code-block:: console

   $ BD-restart.py my_restart.rst

.. _units:

.. rubric:: Units

+-------------------+----------------------------+
| Physical property |             Unit           |
+===================+============================+
|    Temperature    |         kelvin (*K*)       |
+-------------------+----------------------------+
|     Viscosity     |          poise (*P*)       |
+-------------------+----------------------------+
|       Time        |       picosecond (*ps*)    |
+-------------------+----------------------------+
|      Distance     |        angstrom (*Å*)      |
+-------------------+----------------------------+

Set ``energy_unit`` in the JSON file to ``"joule"`` (default),
``"kcal/mol"`` or ``"eV"``. Input forces use the chosen energy unit per
angstrom. Diffusion coefficients are in Å²/ps.

.. rubric:: Building and checking this manual

GitHub Actions rebuilds this manual after each push to ``master``.
The published site keeps the last successful build if the checks fail.
To reproduce the checks locally, make the compiled ``libpyBrown`` library
visible to the dynamic loader and use a separate Python environment.
From the repository root, run

.. code-block:: console

   $ python3.12 -m venv .venv-docs
   $ source .venv-docs/bin/activate
   $ python -m pip install -r docs/requirements.txt
   $ make -C docs check

The check rebuilds the HTML using the local source files, checks references
and runs the examples. Open ``docs/build/html/index.html`` to inspect it.
To generate the PDF with XeLaTeX and latexmk, run ``make -C docs latexpdf``.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   getting_started/installation
   getting_started/preparing_input
   getting_started/lj_cutoff
   getting_started/lj_gauss
   getting_started/wca
   getting_started/colloid
   getting_started/debye_huckel
   getting_started/verlet
   getting_started/cosine_angle
   getting_started/dihedrals
   getting_started/beenakker
   getting_started/running_simulation
   getting_started/custom_potentials

.. toctree::
   :maxdepth: 1
   :caption: API

   modules/box
   modules/bead
   modules/plane
   modules/diffusion
   modules/input
   modules/interactions
   modules/output
   modules/reactions
   modules/native

.. toctree::
   :maxdepth: 1
   :caption: Reference

   reference/authors
   reference/license

.. rubric:: Indices and tables

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
