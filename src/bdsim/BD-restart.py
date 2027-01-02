#!/usr/bin/env python3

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

"""
Resume a fixed-length trajectory with ``BD-restart.py``.

.. code-block:: console

   $ BD-restart.py my_restart.rst

The driver trims output files to the saved line counts and continues
at the next step. It restores the random stream and the original step
number so that matrix and output schedules keep their phase.
See :func:`pyBrown.output.write_to_restart_file` for the record order.

To extend a run, place the new **total** step count in a small JSON
patch and pass it with ``-j``.

.. code-block:: json

   {"number_of_steps": 200000}

.. code-block:: console

   $ BD-restart.py my_restart.rst -j inp_patch.json

The patch updates input keys. Settings already used to construct the
saved box can also be stored in its internal state. Use a fresh run
when changing the physical model.
"""

import click
import pickle
import sys
import time

from contextlib import ExitStack
from tqdm import tqdm

from pyBrown.box import Box
from pyBrown.input import (read_str_file, InputData, normalize_simulation_options,
                           wca_prefactor, lj_cutoff_options, lj_gauss_options, colloid_options,
                           debye_huckel_options, verlet_skin)
from pyBrown.interactions import configure_verlet
from pyBrown.output import timestamp, write_to_xyz_file, write_to_restart_file,\
						   write_to_enr_file,\
						   truncate_output_file_during_restart

@click.command()
@click.argument('restart_filename',
				type = click.Path( exists = True ))
@click.option('-j', '--json-filename',
			  required = False,
			  type = click.Path( exists = True ))
def main(restart_filename, json_filename):

	timestamp( 'Reading restart from {} file', restart_filename )

	if json_filename != None:
		timestamp( 'Reading input patch from {} file', json_filename )
		input_patch = InputData(json_filename).input_data

		if "custom_interactions_filename" in input_patch.keys():
			filename_location = '/'.join( input_patch["custom_interactions_filename"].split('/')[:-1] )
			sys.path.append(filename_location)

	with open(restart_filename, 'rb') as restart_file:
		index_rst = pickle.load(restart_file)
		j_rst = pickle.load(restart_file)
		box_rst = pickle.load(restart_file)
		xyz_file_length_rst = pickle.load(restart_file)
		if box_rst.is_energy: enr_file_length_rst = pickle.load(restart_file)

	input_data = box_rst.inp

	timestamp( 'Input data loaded from the restart file:\n{}', input_data )

	if json_filename != None:
		previous_method = input_data.get("collision_method", "resample")
		previous_wca = wca_prefactor(input_data)
		previous_lj = lj_cutoff_options(input_data)
		previous_gauss = lj_gauss_options(input_data)
		previous_colloid = colloid_options(input_data)
		previous_dh = debye_huckel_options(input_data)
		previous_skin = verlet_skin(input_data)
		for key in input_patch.keys():
			if key in input_data.keys():
				timestamp('Keyword {} updated: from {} to {}', key, input_data[key], input_patch[key])
			else:
				timestamp('Keyword {} introduced: {}', key, input_patch[key])
			input_data[key] = input_patch[key]

		if "custom_interactions_filename" in input_patch.keys():
			sys.path.pop()

		# Validate the combined settings before truncating any output.
		input_data = box_rst.inp = normalize_simulation_options(input_data)
		# The saved box already owns its pair evaluator and its geometry flags.
		if wca_prefactor(input_data) != previous_wca:
			raise ValueError("Start a fresh run to change WCA or its prefactor")
		if lj_cutoff_options(input_data) != previous_lj:
			raise ValueError("Start a fresh run to change the LJ cutoff, its terms or its prefactor")
		if lj_gauss_options(input_data) != previous_gauss:
			raise ValueError("Start a fresh run to change lj_gauss, its LJ prefactor or its cutoff")
		if colloid_options(input_data) != previous_colloid:
			raise ValueError("Start a fresh run to change the colloid potential or its cutoff")
		if debye_huckel_options(input_data) != previous_dh:
			raise ValueError("Start a fresh run to change debye_huckel, its cutoff or its energy unit")
		# The buffer changes the search only. Keep the saved force callbacks.
		skin = verlet_skin(input_data)
		if (skin or previous_skin) and input_data["box_length"] != box_rst.box_length:
			raise ValueError("Start a fresh run to change the box length with Verlet lists")
		if (skin or previous_skin) and input_data["check_overlaps"] != box_rst.overlaps:
			raise ValueError("Start a fresh run to change check_overlaps with Verlet lists")
		if skin != previous_skin:
			configure_verlet(box_rst.interactions, input_data)
			box_rst._configure_overlap_list()
		if input_data.get("collision_method") == "reflect":
			if not box_rst.overlaps or box_rst.is_wall:
				raise ValueError("This restart does not support sphere reflections")
			if previous_method != "reflect" and hasattr(box_rst, "D"):
				box_rst._decompose_D_matrix()

	timestamp( 'Input data patched with the json file:\n{}', input_data )

	disable_progress_bar = not input_data["progress_bar"]

	if box_rst.is_energy:
		energy = True
		n_enr = input_data["enr_write_freq"]
	else:
		energy = False

	if energy: enr_filename = input_data["output_enr_filename"]
	str_filename = input_data["input_str_filename"]
	xyz_filename = input_data["output_xyz_filename"]
	rst_filename = input_data["output_rst_filename"]

	if "filename_range" in input_data.keys():
		if energy: enr_filenames = [ enr_filename.format(j) for j in range(*input_data["filename_range"]) ]
		str_filenames = [ str_filename.format(j) for j in range(*input_data["filename_range"]) ]
		xyz_filenames = [ xyz_filename.format(j) for j in range(*input_data["filename_range"]) ]
		rst_filenames = [ rst_filename.format(j) for j in range(*input_data["filename_range"]) ]
	else:
		if energy: enr_filenames = [ enr_filename ]
		str_filenames = [ str_filename ]
		xyz_filenames = [ xyz_filename ]
		rst_filenames = [ rst_filename ]


	if energy: truncate_output_file_during_restart(enr_filenames[index_rst], enr_file_length_rst)
	truncate_output_file_during_restart(xyz_filenames[index_rst], xyz_file_length_rst)

	dt = input_data["dt"]
	n_steps = input_data["number_of_steps"]
	n_write = input_data["xyz_write_freq"]
	n_diff = input_data["diff_freq"]
	n_lub = input_data["lub_freq"]
	n_chol = input_data["chol_freq"]
	n_restart = input_data["rst_write_freq"]

	for index in range(index_rst, len(str_filenames)):

		extra_output_filenames = []

		if energy:
			enr_filename = enr_filenames[index]
			extra_output_filenames.append(enr_filename)
		str_filename = str_filenames[index]
		xyz_filename = xyz_filenames[index]
		rst_filename = rst_filenames[index]

		start = time.time()

		if index == index_rst:
			bs = box_rst.beads
			box = box_rst
			j0 = j_rst+1
			filemode = 'a'
		else:
			bs = read_str_file(str_filename)
			box = Box(bs, input_data)
			j0 = 0
			filemode = 'w'

		timestamp('Random seed: {}', box.seed)

		with ExitStack() as stack:

			if energy: enr_file = stack.enter_context(open(enr_filename, filemode, buffering = 1))
			xyz_file = stack.enter_context(open(xyz_filename, filemode, buffering = 1))

			for j in tqdm( range(j0, n_steps), disable = disable_progress_bar ):

				if input_data["debug"]: print('STEP {}\n'.format(j))

				if j % n_write == 0:
					write_to_xyz_file(xyz_file, xyz_filename, j, dt, box.beads)



				box.propagate(dt, j%n_diff == 0, j%n_lub == 0, j%n_chol == 0)

				if energy:
					if j % n_enr == 0:
						write_to_enr_file(enr_file, j, dt, box.E, input_data["energy_unit"])

				if j != 0 and j % n_restart == 0:
					write_to_restart_file(rst_filename, index, j, box, xyz_filename, extra_output_filenames)
	
		end = time.time()
	
		print('{} seconds elapsed'.format(end-start))

#-------------------------------------------------------------------------------

if __name__ == '__main__':
	
	main()