.. _running-simulation:

Running simulations
-------------------

Use the driver that matches your stopping condition. If the scripts
are outside your search path, invoke them with their full paths.

.. warning::

   Only load checkpoints you trust. Restart files contain Python pickle
   records, and resuming truncates the matching output files to their
   saved lengths. Keep a separate copy if you need the later frames.

Fixed number of steps
*********************

.. include:: ../../../src/bdsim/BD.py
   :start-after: """
   :end-before: """

Restarting or extending a run
*****************************

.. include:: ../../../src/bdsim/BD-restart.py
   :start-after: """
   :end-before: """

Reaction-driven runs
********************

.. include:: ../../../src/bdsim/BD-NAM.py
   :start-after: """
   :end-before: """

Restarting a reaction-driven run
********************************

.. include:: ../../../src/bdsim/BD-NAM-restart.py
   :start-after: """
   :end-before: """
