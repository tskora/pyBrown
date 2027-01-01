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

Install the documentation dependencies in a Python environment with
NumPy, SciPy and access to the compiled ``libpyBrown`` library. From the repository
root, run

.. code-block:: console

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
