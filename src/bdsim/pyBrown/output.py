# pyBrown is a Brownian and Stokesian dynamics simulation tool
# Copyright (C) 2021  Tomasz Skora (tskora@ichf.edu.pl)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see https://www.gnu.org/licenses.

"""Write trajectory frames, interaction energies and restart checkpoints.

The drivers write coordinates **before** propagating step ``j``. They
evaluate interaction energy at the beginning of that step and save the
box **after** propagation. Thus a checkpoint tagged ``j`` resumes at
``j + 1``. Its stored line counts let the restart driver discard output
written beyond that checkpoint.
"""

import os
import pickle
import shutil
import time

#-------------------------------------------------------------------------------

def timestamp(message, *variables):
	"""Print a local timestamp followed by a formatted message.

	:param str message: Format string passed to ``str.format``.
	:param variables: Positional values for placeholders in the message.
	"""

	date = time.asctime( time.localtime(time.time()) )

	print( '{}: '.format(date) + message.format(*variables) + '\n' )

#-------------------------------------------------------------------------------

def timing(f):
    """Wrap a callable to print the elapsed wall time of each successful call.

    :param f: Callable to measure.
    :returns: A wrapper forwarding arguments and returning the original result.
    """
    def wrap(*args, **kwargs):
        time1 = time.time()
        ret = f(*args, **kwargs)
        time2 = time.time()
        print('{:s} function took {:.3f} ms'.format(f.__name__, (time2-time1)*1000.0))

        return ret
    return wrap

#-------------------------------------------------------------------------------

def truncate_output_file_during_restart(filename, line):
    """Keep the first ``line`` lines of a text output file in place.

    :param str filename: Existing trajectory or energy filename.
    :param int line: Number of lines recorded in the matching checkpoint.

    The function copies the prefix through ``filename + ".tmp"`` and
    rewrites the original file. Validate the restart before this operation
    because the discarded suffix cannot be recovered from the checkpoint.
    """
    
    tmp_filename = filename+'.tmp'
    
    with open(filename, 'r') as source:
        with open(tmp_filename, 'w') as destination:
            for i in range(line):
                destination.write( source.readline() )
                
    with open(filename, 'w') as destination:
        with open(tmp_filename, 'r') as source:
            for line in source:
                destination.write(line)
                
    if os.path.exists(tmp_filename):
        os.remove(tmp_filename)

#-------------------------------------------------------------------------------

def write_to_xyz_file(xyz_file, xyz_filename, j, dt, beads):
	"""Append one XYZ frame to an open trajectory stream.

	:param xyz_file: Writable text stream positioned at the next frame.
	:param str xyz_filename: Name printed on the frame's comment line.
	:param int j: Zero-based timestep index.
	:param float dt: Timestep in ps.
	:param beads: Beads in output order, including fixed particles.

	The first line gives the bead count. The second contains the trajectory
	name and time ``j * dt`` in ps. Each remaining line contains a label
	and the three stored coordinates in Å.

	>>> from io import StringIO
	>>> from pyBrown.bead import Bead
	>>> from pyBrown.output import write_to_xyz_file
	>>> stream = StringIO()
	>>> write_to_xyz_file(stream, "run.xyz", 5, 0.1, [Bead([1., 2., 3.], 1., label="A")])
	>>> stream.getvalue().splitlines()
	['1', 'run.xyz time [ps] 0.5', 'A 1.0 2.0 3.0']
	"""

	xyz_file.write('{}\n'.format(len(beads)))
	xyz_file.write('{} time [ps] {}\n'.format(xyz_filename, j*dt))
	for bead in beads:
		xyz_file.write('{} {} {} {}\n'.format(bead.label, *bead.r))

#-------------------------------------------------------------------------------

def write_to_restart_file(restart_filename, index, j, box, xyz_filename, extra_output_filenames = [], extra_data = None):
	"""Serialize the post-step box and record matching output lengths.

	:param str restart_filename: Checkpoint to overwrite. A second copy is
	    written to the same name with ``2`` appended.
	:param int index: Index of the active structure within a batch.
	:param int j: Last completed step.
	:param box: :class:`~pyBrown.box.Box` with random state and cached matrices.
	:param str xyz_filename: Trajectory whose current line count is saved.
	:param extra_output_filenames: Additional text outputs in reader order.
	:param extra_data: Optional final record, such as reaction pathway counts.

	Each parameter after the filename contributes a separate pickle record,
	with output files represented by line counts. Make pending writes visible
	before calling. Restart readers must consume records in the same order.

	.. warning::

	   Load checkpoints only from trusted sources. Unpickling can execute code.
	"""

	with open(restart_filename, 'wb', buffering = 0) as restart_file:
		pickle.dump(index, restart_file)
		pickle.dump(j, restart_file)
		pickle.dump(box, restart_file)
		pickle.dump(_file_length(xyz_filename), restart_file)
		for extra_output_filename in extra_output_filenames:
			pickle.dump(_file_length(extra_output_filename), restart_file)
		if extra_data != None:
			pickle.dump(extra_data, restart_file)

	shutil.copy(restart_filename, restart_filename+"2")

#-------------------------------------------------------------------------------

def write_to_enr_file(enr_file, j, dt, E, energy_unit_string):
	"""Write the simulation time and total interaction energy for one step.

	:param enr_file: Writable text stream. Step zero also writes a header.
	:param int j: Zero-based timestep index.
	:param float dt: Timestep in ps.
	:param float E: Interaction energy in the chosen output unit.
	:param str energy_unit_string: Unit label for the header. The value
	    supplied as ``E`` is written without conversion.
	"""

	if j == 0:

		first_line_string = 'time/ps energy/{}\n'.format(energy_unit_string)

		enr_file.write(first_line_string)

	line_string = '{} {}\n'

	enr_file.write(line_string.format(j*dt, E))

#-------------------------------------------------------------------------------

def _file_length(filename):
	"""Count lines in an existing text file, returning zero for an empty file."""
	i = -1
	with open(filename, "r") as file:
		for i, l in enumerate(file):
			pass
	return i + 1

#-------------------------------------------------------------------------------