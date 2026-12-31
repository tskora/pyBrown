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

import numpy as np
import json

from pyBrown.bead import Bead, require_reflection_library

#-------------------------------------------------------------------------------

BEENAKKER_MODES = ("rpy_beenakker", "rpy_beenakker_lub")


def normalize_simulation_options(data):
    """Apply method-specific defaults and handle retired options."""
    collision = data.get("collision_method", "resample")
    if collision not in ("resample", "reflect"):
        raise ValueError(f"Unknown collision_method: {collision!r}")
    if collision == "reflect":
        if not data.get("check_overlaps", True):
            raise ValueError("collision_method='reflect' requires check_overlaps=true")
        if "walls" in data:
            raise ValueError("collision_method='reflect' handles spheres only, not walls")
        if data.get("propagation_scheme", "ermak") not in ("ermak", "midpoint"):
            raise ValueError("Sphere reflections require ermak or midpoint")
        if data.get("m_midpoint", 100) <= 0 or data.get("max_move_attempts", 1) <= 0:
            raise ValueError("Sphere reflections require positive m_midpoint and max_move_attempts")
        if str(data.get("hydrodynamics", "")).endswith("_lub") and data.get("overlap_treshold", 0) < 0:
            raise ValueError("Sphere reflections with lubrication require overlap_treshold >= 0")
        require_reflection_library()

    if data.get("hydrodynamics") in BEENAKKER_MODES:
        # Apply before the CLI fills in the legacy Smith cutoffs of zero.
        data = data.copy()
        data.setdefault("ewald_alpha", np.sqrt(np.pi))
        data.setdefault("ewald_real", 3)
        data.setdefault("ewald_imag", 3)

    for key in ("measure_flux", "measure_concentration"):
        if key in data:
            raise ValueError(f"{key} was removed from the integrator. "
                             "Remove the option and analyze the trajectory in postprocessing.")
    if "divergence_term" not in data:
        return data
    if data["divergence_term"]:
        raise ValueError("The explicit divergence_term diagnostic was removed. "
                         "For stochastic drift, use propagation_scheme='midpoint'.")
    data = data.copy()
    del data["divergence_term"]
    return data


class InputData:
    """This is a class parsing and storing input json file.

    :param input_data: keyword-value pairs loaded from the input JSON file
    :type input_data: class: `dictionary`

    Constructor method

    :param input_filename: the name of the input `.json` file with simulalion configuration
    :type input_filename: `string`
    :param obligatory_keywords: the list of obligatory keywords, defaults to `[]`
    :type obligatory_keywords: class: `list`
    :param defaults: the dictionary containg default keyword-value pairs, deaults to `{}`
    :type defaults: class: `dictionary`
    """

    def __init__(self, input_filename, obligatory_keywords = [], defaults = {}, all_keywords = None):
        """Constructor method

        :param input_filename: the name of the input `.json` file with simulalion configuration
        :type input_filename: `string`
        :param obligatory_keywords: the list of obligatory keywords, defaults to `[]`
        :type obligatory_keywords: class: `list`
        :param defaults: the dictionary containg default keyword-value pairs, deaults to `{}`
        :type defaults: class: `dictionary`
        """

        self._read_input_file(input_filename)

        self._complete_with_defaults(defaults)

        self._check_for_missing_keywords(obligatory_keywords)

        if all_keywords is not None:

            self._abort_if_unknown_keyword_present(all_keywords)

    #---------------------------------------------------------------------------

    def _read_input_file(self, input_filename):

        with open(input_filename, "r") as read_file:
            self.input_data = normalize_simulation_options(json.load(read_file))

    #---------------------------------------------------------------------------

    def _complete_with_defaults(self, defaults):

        for default_keyword in defaults.keys():

            if default_keyword not in self.input_data.keys():

                self.input_data[default_keyword] = defaults[default_keyword]

    #---------------------------------------------------------------------------

    def _check_for_missing_keywords(self, obligatory_keywords):

        for keyword in obligatory_keywords:
            assert keyword in self.input_data.keys(),\
                'Missing {} keyword in input JSON file.'.format(keyword)

    #---------------------------------------------------------------------------

    def _abort_if_unknown_keyword_present(self, all_keywords):

        for keyword in self.input_data:
            assert keyword in all_keywords,\
                'Unrecognized {} keyword in input JSON file.'.format(keyword)

    #---------------------------------------------------------------------------

    def __str__(self):

        string_representation = ''

        for keyword in self.input_data.keys():
            string_representation += '{}: {}\n'.format(keyword, self.input_data[keyword])

        return string_representation

    #---------------------------------------------------------------------------

    def __repr__(self):

        return self.__str__()

#-------------------------------------------------------------------------------

def read_str_file(input_str_filename):
    """Reads bead positions and parameters.

    :param input_str_filename: the name of the input `.str` file with bead initial coordinates and parameters
    :type input_str_filename: `string`

    :return: list of bead objects
    :rtype: class: `list` of objects of class: `Bead`
    """

    with open(input_str_filename) as str_file:
        
        beads = []

        for line in str_file:

            line_segments = line.split()

            if line_segments[0] == 'sub':
                label = line_segments[1]
                bead_id = int(line_segments[2])
                coords = np.array([ float(line_segments[i]) for i in range(3, 6) ])
                hydrodynamic_radius = float(line_segments[6])
                charge = float(line_segments[7])
                lennard_jones_radius = float(line_segments[8]) / 2
                lennard_jones_energy = float(line_segments[9])
                mass = float(line_segments[10])

                beads.append( Bead(coords = coords, hydrodynamic_radius = hydrodynamic_radius, label = label, hard_core_radius = lennard_jones_radius, epsilon_LJ = lennard_jones_energy, bead_id = bead_id) )

            if line_segments[0] == 'bond':
                id1 = int( line_segments[1] )
                id2 = int( line_segments[2] )
                dist_eq = float( line_segments[3] )
                force_constant = float( line_segments[5] )

                for b in beads:
                    if b.bead_id == id1:
                        b1 = b

                b1.bonded_with.append(id2)

                b1.bonded_how[id2] = [dist_eq, force_constant]

            if line_segments[0] == 'angle':
                id1 = int( line_segments[2] )
                id2 = int( line_segments[3] )
                id3 = int( line_segments[4] )
                angle_eq = float( line_segments[5] )
                force_constant = float( line_segments[6] )

                for b in beads:
                    if b.bead_id == id1:
                        b1 = b

                b1.angled_with.append([id2, id3])

                b1.angled_how[(id2, id3)] = [angle_eq, force_constant]

    return beads

#-------------------------------------------------------------------------------