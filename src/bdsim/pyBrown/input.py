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

"""Read run settings and particle topology.

A JSON file defines the model and the driver settings. A separate
``.str`` file supplies positions, radii, identifiers and connectivity.
The command-line drivers provide required keys, defaults and allowed
keys to :class:`InputData`. See :ref:`preparing-input` for file formats.
"""

import numpy as np
import json
import math
from numbers import Real

from pyBrown.bead import Bead, require_reflection_library

#-------------------------------------------------------------------------------

BEENAKKER_MODES = ("rpy_beenakker", "rpy_beenakker_lub")


def verlet_skin(data):
    """Return the neighbor-list buffer in Å. Zero or omission disables the list.

    Check the value independently of the interaction so a restart patch
    can adjust the buffer without repeating the stored physical model.
    """
    skin = data.get("verlet_skin", 0.0)
    if (isinstance(skin, bool) or not isinstance(skin, Real)
            or not math.isfinite(skin) or skin < 0):
        raise ValueError("verlet_skin must be a finite nonnegative distance in angstroms")
    return float(skin)


def validate_lj_cutoff(cutoff):
    """Check the length convention and method of a finite LJ potential.

    :param dict cutoff: The JSON object described in :ref:`lj-cutoffs`.
    :raises ValueError: A key, method, unit or distance is invalid.

    The switch starts and ends in the same units. The physical distances
    for the ``sigma`` convention are resolved separately for each pair.
    """
    _validate_cutoff(cutoff, "lennard_jones_cutoff", ("sigma", "angstrom"))


def _validate_cutoff(cutoff, name, units):
    """Check a pair cutoff before resolving the lengths for individual pairs."""
    allowed_units = " or ".join(units)
    if not isinstance(cutoff, dict):
        raise ValueError(f"{name} must be an object")
    method = cutoff.get("method")
    if method not in ("truncate", "shift", "switch"):
        raise ValueError(f"{name}.method must be truncate, shift or switch")
    if cutoff.get("unit") not in units:
        raise ValueError(f"{name}.unit must be {allowed_units}")
    keys = {"distance", "unit", "method"}
    if method == "switch":
        keys.add("switch_from")
    if set(cutoff) != keys:
        raise ValueError(f"{name} for {method} requires exactly {sorted(keys)}")
    for key in ("distance", "switch_from"):
        if key in cutoff:
            value = cutoff[key]
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name}.{key} must be a finite number")
    if cutoff["distance"] <= 0:
        raise ValueError(f"{name}.distance must be positive")
    if method == "switch" and not 0 <= cutoff["switch_from"] < cutoff["distance"]:
        raise ValueError(f"{name} requires 0 <= switch_from < distance")


def debye_huckel_options(data):
    """Return the energy unit and normalized :ref:`debye-huckel` model.

    Specify the relative permittivity and either a Debye length in Å
    or its reciprocal in inverse Å. A zero inverse length requests the
    unscreened minimum-image limit. The optional cutoff is independent
    of LJ diameters. Return None if electrostatics is disabled.
    """
    if "debye_huckel" not in data:
        return None
    opts = data["debye_huckel"]
    if not isinstance(opts, dict):
        raise ValueError("debye_huckel must be an object")
    keys = set(opts) - {"cutoff"}
    if keys not in ({"relative_permittivity", "kappa"}, {"relative_permittivity", "debye_length"}):
        raise ValueError("debye_huckel requires relative_permittivity and exactly one of "
                         "kappa or debye_length, with an optional cutoff")
    for key in keys:
        value = opts[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"debye_huckel.{key} must be a finite number")
    if opts["relative_permittivity"] <= 0:
        raise ValueError("debye_huckel.relative_permittivity must be positive")
    if "debye_length" in opts:
        if opts["debye_length"] <= 0:
            raise ValueError("debye_huckel.debye_length must be positive")
        kappa = 1.0 / float(opts["debye_length"])
    else:
        kappa = float(opts["kappa"])
    if not math.isfinite(kappa) or kappa < 0:
        raise ValueError("debye_huckel.kappa must be finite and nonnegative")
    model = dict(relative_permittivity=float(opts["relative_permittivity"]), kappa=kappa)
    if "cutoff" in opts:
        _validate_cutoff(opts["cutoff"], "debye_huckel.cutoff", ("angstrom",))
        model["cutoff"] = dict(opts["cutoff"])
    unit = data.get("energy_unit", "joule")
    if unit not in ("joule", "kcal/mol", "eV"):
        raise ValueError("debye_huckel requires energy_unit to be joule, kcal/mol or eV")
    return unit, model


def lj_gauss_options(data):
    """Validate the optional :ref:`lj-gauss` interaction and return (alpha, model).

    Gaussian height is measured in mixed LJ energy units. The center
    and standard deviation are multiples of the mixed LJ diameter.
    The optional cutoff applies to the complete pair potential.
    Return None if the model is absent. Normalize into a fresh dictionary
    so that a restart can compare the saved and proposed potentials.
    """
    if "lj_gauss" not in data:
        return None
    if ("colloid" in data or "lennard_jones_cutoff" in data or
            any(data.get(k) for k in ("wca", "lennard_jones_6", "lennard_jones_12"))):
        raise ValueError("lj_gauss includes LJ and cannot be combined with LJ, WCA or colloid")
    opts = data["lj_gauss"]
    keys = {"height", "center", "width"}
    if not isinstance(opts, dict) or set(opts) - {"cutoff"} != keys:
        raise ValueError("lj_gauss requires height, center and width, with an optional cutoff")
    model = {}
    for key in ("height", "center", "width"):
        value = opts[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"lj_gauss.{key} must be a finite number")
        model[key] = float(value)
    if model["height"] < 0:
        raise ValueError("lj_gauss.height must be nonnegative")
    if model["center"] <= 2.0**(1.0/6.0):
        raise ValueError("lj_gauss.center must lie beyond the LJ minimum at 2**(1/6)")
    if model["width"] <= 0:
        raise ValueError("lj_gauss.width must be positive")
    if "cutoff" in opts:
        _validate_cutoff(opts["cutoff"], "lj_gauss.cutoff", ("sigma", "angstrom"))
        model["cutoff"] = dict(opts["cutoff"])
    alpha = data.get("lennard_jones_alpha", 4.0)
    if (isinstance(alpha, bool) or not isinstance(alpha, Real)
            or not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("lj_gauss requires finite positive lennard_jones_alpha")
    return float(alpha), model


def colloid_options(data):
    """Resolve the opt-in :ref:`colloid` model or return None for an ordinary run.

    The effective Hamaker constant is common to all pairs. Repulsion
    requires a separate microscopic LJ length. Return a fresh normalized
    dictionary so restart checks can compare explicit and default settings.
    """
    if "colloid" not in data:
        return None
    if any(data.get(k) for k in ("wca", "lennard_jones_6", "lennard_jones_12")) or "lennard_jones_cutoff" in data:
        raise ValueError("colloid cannot be combined with WCA or standard Lennard-Jones terms")
    opts = data["colloid"]
    if not isinstance(opts, dict):
        raise ValueError("colloid must be an object")
    extra = set(opts) - {"hamaker", "sigma", "attraction", "repulsion", "cutoff"}
    if extra:
        raise ValueError(f"Unknown colloid settings: {sorted(extra)}")
    attraction = opts.get("attraction", True)
    repulsion = opts.get("repulsion", "leading")
    if not isinstance(attraction, bool):
        raise ValueError("colloid.attraction must be true or false")
    if repulsion not in ("none", "leading", "exact"):
        raise ValueError("colloid.repulsion must be none, leading or exact")
    if not attraction and repulsion == "none":
        raise ValueError("colloid requires attraction or repulsion")
    model = dict(attraction=attraction, repulsion=repulsion)
    for name in ("hamaker", "sigma"):
        if name == "sigma" and repulsion == "none" and name not in opts:
            continue
        value = opts.get(name)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"colloid.{name} must be a finite positive number")
        model[name] = float(value)
    if "cutoff" in opts:
        _validate_cutoff(opts["cutoff"], "colloid.cutoff", ("angstrom",))
        model["cutoff"] = dict(opts["cutoff"])
    return model


def lj_cutoff_options(data):
    """Return the complete finite-range LJ settings, or ``None`` for a legacy run.

    Check the switches on the complete model, after merging any restart
    patch. A cutoff never implicitly enables an attractive or repulsive term.

    :returns: The two LJ switches, the prefactor and a copy of the cutoff
        specification, or ``None`` when no cutoff was supplied.
    """
    if "lennard_jones_cutoff" not in data:
        return None
    cutoff = data["lennard_jones_cutoff"]
    validate_lj_cutoff(cutoff)
    if data.get("wca"):
        raise ValueError("WCA has its own cutoff and cannot use lennard_jones_cutoff")
    six = data.get("lennard_jones_6", False)
    twelve = data.get("lennard_jones_12", False)
    if not isinstance(six, bool) or not isinstance(twelve, bool) or not (six or twelve):
        raise ValueError("lennard_jones_cutoff requires lennard_jones_6 or lennard_jones_12 set to true")
    alpha = data.get("lennard_jones_alpha", 4.0)
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not math.isfinite(alpha):
        raise ValueError("lennard_jones_alpha must be finite")
    return six, twelve, float(alpha), cutoff.copy()


def wca_prefactor(data):
    """Return the WCA prefactor (default 4) or ``None`` when WCA is off.

    Both drivers and direct calls to :func:`pyBrown.interactions.set_interactions`
    use the same check. WCA already contains both powers of the Lennard-Jones
    potential. Enabling either LJ term would change the pair law.
    """
    enabled = data.get("wca", False)
    if not isinstance(enabled, bool):
        raise ValueError("wca must be true or false")
    if not enabled:
        return None
    if "lennard_jones_cutoff" in data:
        raise ValueError("WCA has its own cutoff and cannot use lennard_jones_cutoff")
    if data.get("lennard_jones_6") or data.get("lennard_jones_12"):
        raise ValueError("wca cannot be combined with lennard_jones_6 or lennard_jones_12")
    alpha = data.get("lennard_jones_alpha", 4.0)
    if (isinstance(alpha, bool) or not isinstance(alpha, Real)
            or not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("WCA requires finite positive lennard_jones_alpha")
    return float(alpha)


def normalize_simulation_options(data):
    """Validate collision and pair potential options and apply model-specific defaults.

    :param dict data: Settings from JSON, a direct box constructor or a restart.
    :returns: A settings dictionary. Use the return value because normalization
        can make a shallow copy. General driver defaults are applied separately.
    :raises ValueError: Invalid pair or reflection settings, an unknown collision
        method or a retired option that cannot be honored.
    :raises RuntimeError: Reflection is requested with an older native library.

    For Beenakker modes the Ewald defaults are applied before the driver's
    generic defaults. Explicit values take precedence. An inactive historical
    ``divergence_term`` is discarded to allow compatible restarts.

    >>> from pyBrown.input import normalize_simulation_options
    >>> opts = normalize_simulation_options(dict(hydrodynamics="rpy_beenakker", ewald_real=4))
    >>> opts["ewald_real"], opts["ewald_imag"]
    (4, 3)
    """
    debye_huckel_options(data)
    lj_gauss_options(data)
    wca_prefactor(data)
    colloid_options(data)
    verlet_skin(data)
    if "lennard_jones_cutoff" in data:
        validate_lj_cutoff(data["lennard_jones_cutoff"])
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
    """Read a JSON object and expose the completed settings as ``input_data``.

    :param input_filename: Path to the JSON settings file.
    :param obligatory_keywords: Keys that must exist after defaults are applied.
    :param dict defaults: Values to insert for absent keys. Explicit values
        from the file or model-specific normalization take precedence.
    :param all_keywords: Allowed keys, including defaulted ones. Passing
        ``None`` skips the unknown-key check.
    :raises AssertionError: A required key is missing or a key is outside
        the supplied allowed set when Python assertions are enabled.

    The accepted key sets depend on the driver. To reproduce a driver run
    programmatically, use its keyword lists and defaults.
    """

    def __init__(self, input_filename, obligatory_keywords = [], defaults = {}, all_keywords = None):
        """Load, normalize and complete settings before checking required and allowed keys."""

        self._read_input_file(input_filename)

        self._complete_with_defaults(defaults)

        self._check_for_missing_keywords(obligatory_keywords)

        if all_keywords is not None:

            self._abort_if_unknown_keyword_present(all_keywords)

    #---------------------------------------------------------------------------

    def _read_input_file(self, input_filename):
        """Decode the JSON object and normalize options that depend on the selected model."""

        with open(input_filename, "r") as read_file:
            self.input_data = normalize_simulation_options(json.load(read_file))

    #---------------------------------------------------------------------------

    def _complete_with_defaults(self, defaults):
        """Insert only keys still absent after model-specific normalization."""

        for default_keyword in defaults.keys():

            if default_keyword not in self.input_data.keys():

                self.input_data[default_keyword] = defaults[default_keyword]

    #---------------------------------------------------------------------------

    def _check_for_missing_keywords(self, obligatory_keywords):
        """Check for all required keys in the completed settings."""

        for keyword in obligatory_keywords:
            assert keyword in self.input_data.keys(),\
                'Missing {} keyword in input JSON file.'.format(keyword)

    #---------------------------------------------------------------------------

    def _abort_if_unknown_keyword_present(self, all_keywords):
        """Check the completed settings against the driver's accepted key set."""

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

def _read_angle(fields, by_id):
    """Keep harmonic angles and restraints on their cosine independent."""
    if len(fields) != 7 or fields[1] not in ("angle", "cos"):
        raise ValueError("expected angle angle or angle cos followed by i j k theta0 K")
    i, j, k = map(int, fields[2:5])
    for bead_id in (i, j, k):
        if bead_id not in by_id:
            raise ValueError(f"unknown bead ID {bead_id}")
    theta0, coefficient = map(float, fields[5:7])
    first = by_id[i]
    if fields[1] == "cos":
        first.add_cosine_angle(j, k, theta0, coefficient)
    else:
        first.angled_with.append([j, k])
        first.angled_how[(j, k)] = [theta0, coefficient]


def _read_dihedral(fields, by_id):
    """Translate a structure-file torsion to a harmonic or periodic term."""
    counts = {"angle": 8, "cos": 9, "periodic": 9}
    if len(fields) < 2 or fields[1] not in counts:
        raise ValueError("expected dihe angle, dihe cos or dihe periodic")
    kind = fields[1]
    if len(fields) != counts[kind]:
        raise ValueError(f"dihe {kind} requires {counts[kind]} fields")

    ids = tuple(map(int, fields[2:6]))
    for bead_id in ids:
        if bead_id not in by_id:
            raise ValueError(f"unknown bead ID {bead_id}")
    first = by_id[ids[0]]
    if kind == "angle":
        first.add_dihedral(*ids[1:], force_constant=float(fields[7]), angle=float(fields[6]))
        return

    k, n, phase = float(fields[6]), int(fields[7]), float(fields[8])
    if kind == "cos":
        # BD_BOX stores the cosine of a phase restricted to 0 or pi.
        if phase not in (-1.0, 1.0):
            raise ValueError("dihe cos expects cos(delta) = +1 or -1")
        phase = 0.0 if phase == 1.0 else 180.0
    first.add_dihedral(*ids[1:], force_constant=k, angle=phase, multiplicity=n)


def read_str_file(input_str_filename):
    """Read bead records and attach each bonded interaction to its first listed bead.

    :param input_str_filename: Path to a whitespace-delimited structure file.
    :returns: A list of :class:`~pyBrown.bead.Bead` objects in ``sub`` record order.

    Use unique integer IDs and place particle definitions before their
    connectivity records. The parser consumes these fields.

    * ``sub label id x y z a charge sigma epsilon mass`` stores the center,
      hydrodynamic radius ``a`` and Lennard-Jones parameters. The bead's
      Lennard-Jones radius is ``sigma / 2``. The signed ``charge`` is stored
      in units of the elementary charge for :ref:`debye-huckel`. The
      integrator ignores the mass field.
    * ``bond id1 id2 r0 rmax k`` associates ``[r0, k]`` with the second ID
      on the first bead. The harmonic interaction ignores ``rmax``.
    * ``angle angle i j k theta0 K`` restrains the angle at bead j.
      ``angle cos i j k theta0 K`` restrains its cosine. Both read
      ``theta0`` in degrees. See :ref:`cosine-angle` for coefficient units.
    * ``dihe angle``, ``dihe cos`` and ``dihe periodic`` attach harmonic and
      periodic terms to one ordered quartet. See :ref:`dihedrals` for the
      parameter order and the two different phase conventions.

    Repeated cosine angle and dihedral records add contributions. Lengths are in Å.

    :raises ValueError: An angle or dihedral record is invalid or references ambiguous IDs.
    """

    with open(input_str_filename) as str_file:
        
        beads = []
        angular_records = []

        for line_number, line in enumerate(str_file, 1):

            line_segments = line.split()
            if not line_segments:
                continue

            if line_segments[0] in ('angle', 'dihe'):
                angular_records.append((line_number, line.partition('#')[0].split()))
                continue

            if line_segments[0] == 'sub':
                label = line_segments[1]
                bead_id = int(line_segments[2])
                coords = np.array([ float(line_segments[i]) for i in range(3, 6) ])
                hydrodynamic_radius = float(line_segments[6])
                charge = float(line_segments[7])
                lennard_jones_radius = float(line_segments[8]) / 2
                lennard_jones_energy = float(line_segments[9])
                mass = float(line_segments[10])

                beads.append( Bead(coords = coords, hydrodynamic_radius = hydrodynamic_radius, label = label, hard_core_radius = lennard_jones_radius, epsilon_LJ = lennard_jones_energy, bead_id = bead_id, charge = charge) )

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

    if angular_records:
        by_id = {bead.bead_id: bead for bead in beads}
        if len(by_id) != len(beads):
            raise ValueError(f"{input_str_filename}: angles and dihedrals require unique bead IDs")
        for line_number, fields in angular_records:
            is_angle = fields[0] == "angle"
            try:
                if is_angle:
                    _read_angle(fields, by_id)
                else:
                    _read_dihedral(fields, by_id)
            except ValueError as exc:
                kind = "angle" if is_angle else "dihedral"
                raise ValueError(f"{input_str_filename}:{line_number}: invalid {kind}: {exc}") from exc

    return beads

#-------------------------------------------------------------------------------
