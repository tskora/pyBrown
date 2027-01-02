.. _native-kernels:

Python–C interface
==================

:mod:`pyBrown.bead`, :mod:`pyBrown.neighbor_list` and
:mod:`pyBrown.diffusion` call ``libpyBrown``
through ``ctypes``. NumPy owns the arrays, and the pointers stay valid
for the duration of a call. Each wrapper supplies aligned, C-contiguous
buffers of type ``float64`` for real values or ``intc`` for C integers.
Output arrays must be writable. The native routines never keep pointers
to these arrays after returning.

The following notes come from the C sources. They describe the buffers
seen by the kernels. The Python functions accept the full arrays
described in the corresponding API pages.

Pair geometry
-------------

.. include:: ../../../src/bdsim/clib/bead.c
   :start-after: /* sphinx:pair-geometry
   :end-before: */

Verlet neighbor search
----------------------

.. automodule:: pyBrown.neighbor_list
   :members:

.. include:: ../../../src/bdsim/clib/bead.c
   :start-after: /* sphinx:verlet
   :end-before: */

Exclusions and contact search
-----------------------------

.. include:: ../../../src/bdsim/clib/bead.c
   :start-after: /* sphinx:pair-exclusions
   :end-before: */

.. include:: ../../../src/bdsim/clib/bead.c
   :start-after: /* sphinx:contact-search
   :end-before: */

.. autofunction:: pyBrown.bead._reflect_remaining

Packing a mobility matrix
-------------------------

.. autofunction:: pyBrown.diffusion._pair_inputs

.. include:: ../../../src/bdsim/clib/diff_tensor.c
   :start-after: /* sphinx:mobility-buffers
   :end-before: */

Pair resistance and lubrication
-------------------------------

.. include:: ../../../src/bdsim/clib/diff_tensor.c
   :start-after: /* sphinx:pair-resistance
   :end-before: */

.. include:: ../../../src/bdsim/clib/diff_tensor.c
   :start-after: /* sphinx:resistance-assembly
   :end-before: */
