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

import math
import warnings
import numpy as np

from scipy.constants import Boltzmann
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotrf, dtrtri, dposv

from pyBrown.bead import (compute_pointer_pbc_matrix, compute_pointer_immobile_pbc_matrix,
                          check_overlaps, build_connection_matrix, reflect_sphere_step)
from pyBrown.diffusion import (RPY_M_matrix, RPY_Smith_M_matrix, RPY_Beenakker_M_matrix,
                               JO_R_lubrication_correction_matrix, validate_beenakker_parameters)
from pyBrown.input import BEENAKKER_MODES, normalize_simulation_options
from pyBrown.interactions import set_interactions, kcal_per_mole_to_joule, eV_to_joule
from pyBrown.output import timing
from pyBrown.plane import Plane
from pyBrown.reactions import set_reactions

#-------------------------------------------------------------------------------

_LUBRICATED = ("rpy_lub", "rpy_smith_lub", "rpy_beenakker_lub")
_SMITH = ("rpy_smith", "rpy_smith_lub")


class Box():
	"""This is a class representing simulation box and allowing to propagate dynamics.

	Constructor method

	:param beads: list of bead objects
	:type beads: class: `list` of objects of class: `Bead`
	:param input_data: class: `dictionary`
	:type input_data: keyword-value pairs
	"""

	def __init__(self, beads, input_data):

		self.beads = beads
		self.inp = normalize_simulation_options(input_data)
		self.box_length = self.inp["box_length"]

		self._initialize_pseudorandom_number_generation()

		self._handle_bead_mobility()
		self._handle_bead_labels()

		self._set_physical_constants()

		self.hydrodynamics = self.inp["hydrodynamics"]
		if self.hydrodynamics == "nohi":
			self._compute_Dff_matrix()
			self._decompose_D_matrix()

		elif self.hydrodynamics in _SMITH or self.hydrodynamics in BEENAKKER_MODES:
			self._set_ewald_summation_parameters()
			if self.hydrodynamics in BEENAKKER_MODES:
				validate_beenakker_parameters(self.box_length, self.alpha, self.m_max, self.n_max)
		elif self.hydrodynamics not in ("rpy", "rpy_lub"):
			raise ValueError(f"Unknown hydrodynamics mode: {self.hydrodynamics!r}")

		if self.hydrodynamics in _LUBRICATED:
			self.lubrication_cutoff = self.inp["lubrication_cutoff"]
			self.cichocki_correction = self.inp["cichocki_correction"]

		self.propagation_scheme = self.inp["propagation_scheme"]
		if self.propagation_scheme == "midpoint":
			self.m_midpoint = self.inp["m_midpoint"]

		self.overlaps = self.inp["check_overlaps"]

		if self.overlaps:
			self.connection_matrix = build_connection_matrix(self.beads)
			if self._check_overlaps():
				raise AssertionError('starting configuration contains overlaps')

		self.is_energy = False
		if "enr_write_freq" in self.inp.keys():
			self.is_energy = True

		self._initialize_force()

		self._initialize_interactions()

		self._initialize_reactions()

		if self.inp["hydrodynamics"] != "nohi" or len(self.interactions) > 0 or len(self.reactions) > 0:
			self.rij_is_needed = True
			if len(self.immobile_beads) > 0:
				self.rik_is_needed = True
			else:
				self.rik_is_needed = False
				self.rik = np.zeros((0,0))
		else:
			self.rij_is_needed = False
			self.rik_is_needed = False

		self.is_wall = False
		if "walls" in self.inp.keys():
			self.is_wall = True
			walls = self.inp["walls"]
			self.planes = []
			for index in range(len(walls["normal"])):
				self.planes.append( Plane(plane_point = walls["plane_point"][index], normal_vector = walls["normal"][index]) )
			print(self.planes)

	#-------------------------------------------------------------------------------

	def __setstate__(self, state):

		# Pickle bypasses __init__. Check old restarts before any output is truncated.
		if state.get("is_flux", False) or state.get("is_concentration", False):
			raise ValueError("Online flux/concentration measurements were removed. "
			                 "Use the previous pyBrown version to resume this restart.")
		self.__dict__.update(state)
		self.inp = normalize_simulation_options(self.inp)
		# Old inactive measurement flags did not add records to the restart stream.
		self.__dict__.pop("is_flux", None)
		self.__dict__.pop("is_concentration", None)

		# Older restarts could store a noise factor from a different step.
		# Check once at load time and keep valid factors bit-for-bit.
		if self.hydrodynamics != "nohi" and hasattr(self, "D") and self.D.size:
			B = getattr(self, "B", None)
			atol = np.finfo(float).eps * len(self.D) * np.max(np.diag(self.D))
			if B is None or B.shape != self.D.shape or not np.allclose(
					B @ B.T, self.D, rtol=1e-12, atol=atol):
				warnings.warn("Rebuilding inconsistent noise factor from the saved diffusion matrix.",
				              RuntimeWarning, stacklevel=2)
				self._decompose_D_matrix()

	#-------------------------------------------------------------------------------

	def _refresh_box(self):

		self._handle_bead_mobility()
		self._handle_bead_labels()

		self.hydrodynamics = self.inp["hydrodynamics"]
		if self.hydrodynamics == "nohi":
			self._compute_Dff_matrix()
			self._decompose_D_matrix()

		if self.overlaps:
			self.connection_matrix = build_connection_matrix(self.beads)
			if self._check_overlaps():
				raise AssertionError('starting configuration contains overlaps')

		self._initialize_force()

		self._initialize_interactions()

		# self._initialize_reactions()

		if self.inp["hydrodynamics"] != "nohi" or len(self.interactions) > 0 or len(self.reactions) > 0:
			self.rij_is_needed = True
			if len(self.immobile_beads) > 0:
				self.rik_is_needed = True
			else:
				self.rik_is_needed = False
				self.rik = []
		else:
			self.rij_is_needed = False
			self.rik_is_needed = False

		if self.rij_is_needed: self._compute_rij_matrix()
		if self.rik_is_needed: self._compute_rik_matrix()

	#-------------------------------------------------------------------------------

	# @timing
	def propagate(self, dt, build_Dff = True, build_Dnf = True, cholesky = True):
		"""Single propagation of dynamics

		:param dt: timestep
		:type dt: `float`
		:param build_Dff: switch on/off building Rotne-Prager-Yamakawa tensor in this step, defaults to `True`
		:type build_Dff: `bool`
		:param build_Dnf: switch on/off computing lubrication correction in this step, defaults to `True`
		:type build_Dnf: `bool`
		:param cholesky: refresh the noise factor even if the diffusion matrix is unchanged.
			Rebuilding the diffusion matrix always refreshes its factor.
		:type cholesky: `bool`
		"""

		if self.is_wall:
			self.crossed_wall = False

		# There is no previous diffusion matrix to reuse on the first HI step.
		if not hasattr(self, "D"):
			build_Dff = build_Dnf = True

		# Forces and reactions need current geometry even when hydrodynamics is frozen.
		geometry_for_interactions = bool(self.interactions or self.reactions)
		if self.rij_is_needed and (geometry_for_interactions or self._hydrodynamic_geometry_needed(build_Dff, build_Dnf)):
			self._compute_rij_matrix()
		if self.rik_is_needed and geometry_for_interactions:
			self._compute_rik_matrix()

		previous_mobile = self.mobile_bead_indices
		self._check_for_reactions()

		if self.rij_is_needed and not self.mobile_beads: return

		# A reaction can change which beads the stored HI matrices describe.
		if previous_mobile != self.mobile_bead_indices:
			build_Dff = build_Dnf = True

		# Both collision methods require B B.T = D at the start of the step.
		# With lubrication, refreshing only the far field leaves total D frozen.
		update_diffusion = self.hydrodynamics != "nohi" and (
			build_Dnf if self.hydrodynamics in _LUBRICATED else build_Dff)
		cholesky = cholesky or update_diffusion

		if self.hydrodynamics != "nohi":

			if build_Dff:
				self._compute_Dff_matrix()

			if build_Dnf and self.hydrodynamics in _LUBRICATED:
				self._compute_Dtot_matrix(cholesky=cholesky)
			elif cholesky:
				self._decompose_D_matrix()

		self._compute_forces()

		if self.inp.get("collision_method") == "reflect":
			self._reflected_step(dt, build_Dff, build_Dnf, update_diffusion)
		elif self.propagation_scheme == "ermak":
			self._ermak_step(dt)
		elif self.propagation_scheme == "midpoint":
			self._midpoint_step(dt, build_Dff, build_Dnf, cholesky)

		self._keep_beads_in_box()

	#-------------------------------------------------------------------------------

	def _ermak_step(self, dt):

		self._deterministic_step(dt)

		if self.is_wall:
			# print(self.crossed_wall)
			deterministic_lead_to_crossing = self.crossed_wall
			self.crossed_wall = False

		count_move_attempts = 0

		while True:

			count_move_attempts += 1
			if count_move_attempts > self.inp["max_move_attempts"]:
				raise AssertionError('maximal number of move attempts exceeded')

			self._generate_random_vector()
			noise_product = self._stochastic_product()

			self._stochastic_step(dt, product = noise_product)

			if self.is_wall:
				if self.crossed_wall and not deterministic_lead_to_crossing:
					self._stochastic_step(dt, mult = -1, product = noise_product)
					self.crossed_wall = False
					continue
				elif not self.crossed_wall and deterministic_lead_to_crossing:
					self._stochastic_step(dt, mult = -1, product = noise_product)
					self.crossed_wall = False
					continue

			if self.overlaps:

				if self._check_overlaps():
					self._stochastic_step(dt, mult = -1, product = noise_product)
				else:
					break

			else:

				break


		if self.inp["verbose"]: print('move attempts: {}'.format(count_move_attempts))

	#-------------------------------------------------------------------------------

	def _midpoint_step(self, dt, build_Dff, build_Dnf, cholesky):

		# Matrix builders allocate new arrays; retain the old arrays by reference.
		# Do not update these matrices in place while a predictor is active.
		D0 = self.D

		B0 = self.B

		lubricated = self.hydrodynamics in _LUBRICATED
		if lubricated:

			Mff0 = self.Mff

			Rff0 = self.Rff

		# The initial diffusion matrix and force stay fixed during all trials.
		deterministic_displacement = self._deterministic_displacement(dt)
		self._deterministic_step(dt, mult = 1.0 / self.m_midpoint, displacement = deterministic_displacement)

		count_move_attempts = 0

		while True:

			count_move_attempts += 1
			if count_move_attempts > self.inp["max_move_attempts"]:
				raise AssertionError('maximal number of move attempts exceeded')

			self._generate_random_vector()
			noise_product = self._stochastic_product()

			self._stochastic_step(dt, mult = 1.0 / self.m_midpoint, product = noise_product)

			if self.is_wall:
				if self.crossed_wall:
					self._stochastic_step(dt, mult = -1.0 / self.m_midpoint, product = noise_product)
					continue#here i am

			if self.overlaps:

				if self._check_overlaps():
					self._stochastic_step(dt, mult = -1.0 / self.m_midpoint, product = noise_product)
					continue

			# The predictor geometry is only consumed by hydrodynamic matrix builders.
			if self._hydrodynamic_geometry_needed(build_Dff, build_Dnf):
				self._compute_rij_matrix()

			if self.hydrodynamics != "nohi" and build_Dff:
				self._compute_Dff_matrix()

			if self.hydrodynamics == "nohi":
				# Constant diagonal diffusion: both midpoint corrections vanish.
				deterministic_drift = np.zeros_like(self.F)
				stochastic_drift = np.zeros_like(self.F)
			else:
				deterministic_drift, stochastic_drift = self._midpoint_corrections(
					dt, D0, B0, deterministic_displacement, noise_product, lubricated and build_Dnf)

			if self.inp["debug"]: print('stochastic drift: {}'.format(stochastic_drift))

			drift = stochastic_drift + deterministic_drift

			self.D = D0

			self.B = B0

			if lubricated:

				self.Mff = Mff0

				self.Rff = Rff0

			self._deterministic_step(dt, mult = 1.0 - 1.0 / self.m_midpoint, displacement = deterministic_displacement)

			self._stochastic_step(dt, mult = 1.0 - 1.0 / self.m_midpoint, product = noise_product)

			if self.inp["debug"]: print('DRIFT STEP\n')

			self._translate_beads(drift)

			if self.overlaps:

				if self._check_overlaps():
					self._deterministic_step(dt, mult = -(1.0 - 1.0 / self.m_midpoint), displacement = deterministic_displacement)
					self._stochastic_step(dt, mult = -1, product = noise_product)
					self._translate_beads(-drift)
				else:
					break

			else:

				break


		if self.inp["verbose"]: print('move attempts: {}'.format(count_move_attempts))

	#-------------------------------------------------------------------------------

	def _reflected_step(self, dt, build_Dff, build_Dnf, update_diffusion):
		"""Use one Wiener increment for the predictor and the full step."""
		deterministic = self._deterministic_displacement(dt)
		self._generate_random_vector()
		noise = self._stochastic_product()
		proposal = deterministic + math.sqrt(2 * dt) * noise

		def reflect(displacement):
			return reflect_sphere_step(
				self.beads, self.mobile_bead_indices, self.connection_matrix,
				self.box_length, self.inp["overlap_treshold"], displacement,
				self.D, self.inp["max_move_attempts"])

		if self.propagation_scheme == "midpoint" and update_diffusion:
			# Never evaluate lubrication inside a hard core. The predictor
			# is temporary: the corrected path starts at the original q.
			predictor = reflect(proposal / self.m_midpoint)
			positions = [bead.r for bead in self.mobile_beads]
			D0, rij0 = self.D, self.rij
			lubricated = self.hydrodynamics in _LUBRICATED
			if lubricated:
				Mff0, Rff0 = self.Mff, self.Rff
			try:
				for bead, xyz in zip(self.mobile_beads, predictor):
					bead.r = xyz
				self._compute_rij_matrix()
				if build_Dff:
					self._compute_Dff_matrix()
				force_drift, noise_drift = self._midpoint_corrections(
					dt, D0, self.B, deterministic, noise, lubricated and build_Dnf)
				proposal += force_drift + noise_drift
			finally:
				for bead, xyz in zip(self.mobile_beads, positions):
					bead.r = xyz
				self.D, self.rij = D0, rij0
				if lubricated:
					self.Mff, self.Rff = Mff0, Rff0

		for bead, xyz in zip(self.mobile_beads, reflect(proposal)):
			if bead.r.dtype == np.float64:
				bead.r[:] = xyz
			else:
				bead.r = xyz.copy()

	#-------------------------------------------------------------------------------

	def _midpoint_corrections(self, dt, D0, B0, deterministic_displacement, noise_product, use_resistance):
		z = solve_triangular(B0.T, self.N, lower=False)
		if use_resistance:
			# D* = kBT M*. Reuse the initial dt M0 F displacement.
			Mz, MF = self._solve_midpoint_resistance(z)
			predictor_noise = self.kBT * Mz
			deterministic_drift = self.m_midpoint / 2 * (dt * MF - deterministic_displacement)
		else:
			# Plain RPY or a frozen total diffusion matrix.
			predictor_noise = self.D @ z
			deterministic_drift = self.m_midpoint * dt / ( 2 * self.kBT ) * ( self.D - D0 ) @ self.F
		stochastic_drift = self.m_midpoint / 2 * math.sqrt(2 * dt) * (predictor_noise - noise_product)
		return deterministic_drift, stochastic_drift

	#-------------------------------------------------------------------------------

	def _solve_midpoint_resistance(self, z):
		"""Apply M* = (R*)^-1 to z and F without forming the predictor inverse."""

		R = self._total_resistance_matrix()
		forced = np.any(self.F)
		rhs = np.column_stack((z, self.F)) if forced else z
		# Resistance is symmetric positive definite in the physical regime.
		# Factor once for both right-hand sides; keep R and rhs intact for fallback.
		_, solution, info = dposv(R, rhs, lower=True)
		if info < 0:
			raise ValueError("Invalid argument to dposv: {}".format(-info))
		# Check the actual full matrix, not just the triangle used by LAPACK.
		# Separate RHS scales also protect a small force beside a large noise vector.
		if info > 0 or not np.all(np.max(np.abs(R @ solution - rhs), axis=0)
		                         <= 1e-10 * np.max(np.abs(rhs), axis=0)):
			solution = np.linalg.solve(R, rhs)
		if forced:
			return solution[:, 0], solution[:, 1]
		return solution, 0.0

	#-------------------------------------------------------------------------------

	def _deterministic_displacement(self, dt):

		if self.hydrodynamics != "nohi":
			return dt / self.kBT * self.D @ self.F
		return dt / self.kBT * self.D * self.F

	def _deterministic_step(self, dt, mult = 1.0, displacement = None):

		if displacement is None:
			displacement = self._deterministic_displacement(dt)
		FX = displacement * mult

		if self.inp["debug"]: print('DETERMINISTIC STEP\n')

		self._translate_beads(FX)

	#-------------------------------------------------------------------------------

	def _stochastic_product(self):

		if self.hydrodynamics == "nohi":
			return self.B * self.N
		return self.B @ self.N

	def _stochastic_step(self, dt, mult = 1.0, product = None):

		if product is None:
			product = self._stochastic_product()
		BX = product * math.sqrt(2 * dt) * mult

		if self.inp["debug"]: print('STOCHASTIC STEP\n')

		self._translate_beads(BX)

	#-------------------------------------------------------------------------------

	def _translate_beads(self, vector):

		for i, bead in enumerate( self.mobile_beads ):
			if self.is_wall:
				crossed_wall_now = bead.translate_and_check_for_plane_crossing( vector[3 * i: 3 * (i + 1)], self.planes )
				self.crossed_wall = self.crossed_wall or crossed_wall_now
			else: bead.translate( vector[3 * i: 3 * (i + 1)] )

		if self.inp["debug"]: print('translation vector: {}\n'.format(vector.tolist()))

	#-------------------------------------------------------------------------------

	def _generate_random_vector(self):

		self.N = self.pseudorandom_number_generator.normal(0.0, 1.0, 3 * len(self.mobile_beads))

		self.draw_count += 3 * len(self.mobile_beads)

		if self.inp["debug"]: print('random vector: {}\n'.format(self.N.tolist()))

	#-------------------------------------------------------------------------------

	# @timing
	def _compute_forces(self):

		self.E = 0.0

		self._prepare_external_force()

		for interaction in self.interactions:

			self.E += interaction.compute_forces_and_energy(mobile_beads = self.mobile_beads, pointers_mobile = self.rij, F = self.F, immobile_beads = self.immobile_beads, pointers_mobile_immobile = self.rik)

		if self.inp["energy_unit"] == "joule":

			pass

		elif self.inp["energy_unit"] == "kcal/mol":

			# self.E = kcal_per_mole_to_joule(self.E)

			self.F = kcal_per_mole_to_joule(self.F)

		elif self.inp["energy_unit"] == "eV":

			# self.E = eV_to_joule(self.E)

			self.F = eV_to_joule(self.F)

	#-------------------------------------------------------------------------------

	def _check_for_reactions(self):

		for reaction in self.reactions:

			reaction.check_for_reactions(mobile_beads = self.mobile_beads, immobile_beads = self.immobile_beads, pointers_mobile = self.rij, pointers_mobile_immobile = self.rik)

			if reaction.end_simulation:

				self.end_simulation = True

				self.which_reaction_happened = reaction.reaction_name

				break

			if reaction.refresh_box:

				self._refresh_box()

	#-------------------------------------------------------------------------------

	def _prepare_external_force(self):

		if self.is_external_force_region:

			self._prepare_region_dependent_external_force()

		else:

			self.F = np.array(list(self.Fex)*(len(self.mobile_beads)))

	#-------------------------------------------------------------------------------

	# @timing
	def _check_overlaps(self):

		return check_overlaps(self.beads, self.box_length, self.inp["overlap_treshold"], self.connection_matrix)

	#-------------------------------------------------------------------------------

	def _hydrodynamic_geometry_needed(self, build_Dff, build_Dnf):

		return self.hydrodynamics != "nohi" and (
			build_Dff or (build_Dnf and self.hydrodynamics in _LUBRICATED))

	#-------------------------------------------------------------------------------

	# @timing
	def _compute_rij_matrix(self):

		self.rij = compute_pointer_pbc_matrix(self.mobile_beads, self.box_length)

	#-------------------------------------------------------------------------------

	# @timing
	def _compute_rik_matrix(self):

		self.rik = compute_pointer_immobile_pbc_matrix(self.mobile_beads, self.immobile_beads, self.box_length)

	#-------------------------------------------------------------------------------

	# @timing
	def _compute_Dff_matrix(self):

		if self.hydrodynamics == "nohi":

			self.D = self.kBT * 10**19 / 6 / np.pi / np.array( [ self.mobile_beads[i//3].a for i in range(3*len(self.mobile_beads)) ] ) / self.viscosity

			if self.inp["debug"]: print('far field diffusion matrix: {}\n'.format(self.D.tolist()))

			return

		if self.hydrodynamics in _SMITH:
			mobility = RPY_Smith_M_matrix(self.mobile_beads, self.rij, self.box_length, self.alpha, self.m_max, self.n_max)
		elif self.hydrodynamics in BEENAKKER_MODES:
			mobility = RPY_Beenakker_M_matrix(self.mobile_beads, self.rij, self.box_length, self.alpha, self.m_max, self.n_max)
		else:
			mobility = RPY_M_matrix(self.mobile_beads, self.rij)

		if self.hydrodynamics in _LUBRICATED:
			self.Mff = mobility
			self.Mff *= 10**19
			self.Mff /= self.viscosity
			self.Rff = np.linalg.inv( self.Mff )

			if self.inp["debug"]: print('far field mobility matrix: {}\n'.format(self.Mff.tolist()))
			if self.inp["debug"]: print('far field resistance matrix: {}\n'.format(self.Rff.tolist()))
		else:
			self.D = mobility
			self.D *= self.kBT * 10**19 / self.viscosity

			if self.inp["debug"]: print('far field diffusion matrix: {}\n'.format(self.D.tolist()))

	#-------------------------------------------------------------------------------

	def _total_resistance_matrix(self):

		R = JO_R_lubrication_correction_matrix(self.mobile_beads, self.rij, self.lubrication_cutoff, self.cichocki_correction) * self.viscosity / 10**19 + self.Rff
		if self.inp["debug"]: print('total resistance matrix: {}\n'.format(R.tolist()))
		return R

	def _cholesky_from_resistance(self):
		"""Return the lower Cholesky factor of kBT R^-1 in the original bead order."""

		# J reverses both axes. If J R J = U.T @ U, then
		# B = sqrt(kBT) J U^-1 J is lower triangular with positive diagonal.
		# This preserves the mapping of each random vector to a displacement.
		upper, info = dpotrf(self.R[::-1, ::-1], lower=False, clean=True)
		if info > 0:
			# Let the original inverse + Cholesky handle borderline matrices.
			return None
		if info < 0:
			raise ValueError("Invalid argument to dpotrf: {}".format(-info))
		# Only the private factor may be overwritten. R is needed after the step.
		inverse, info = dtrtri(upper, lower=False, overwrite_c=True)
		if info != 0:
			raise np.linalg.LinAlgError("Triangular inversion failed (info={})".format(info))
		return math.sqrt(self.kBT) * inverse[::-1, ::-1]

	# @timing
	def _compute_Dtot_matrix(self, cholesky=False):

		self.R = self._total_resistance_matrix()
		# Propagation needs both matrices. Standalone callers may request D alone.
		factor = self._cholesky_from_resistance() if cholesky and self.kBT > 0 else None

		if factor is None:
			self.D = self.kBT * np.linalg.inv(self.R)
		else:
			self.B = factor
			self.D = factor @ factor.T

		if self.inp["debug"]: print('total diffusion matrix: {}\n'.format(self.D.tolist()))
		if factor is not None:
			if self.inp["debug"]: print('decomposed diffusion matrix: {}\n'.format(self.B.tolist()))
		elif cholesky:
			self._decompose_D_matrix()

	#-------------------------------------------------------------------------------

	# @timing
	def _decompose_D_matrix(self):

		if self.hydrodynamics == "nohi":

			self.B = np.sqrt( self.D )

		else:

			self.B = np.linalg.cholesky(self.D)

			if self.inp["debug"]: print('decomposed diffusion matrix: {}\n'.format(self.B.tolist()))

	#-------------------------------------------------------------------------------

	def _keep_beads_in_box(self):

		for i, bead in enumerate( self.mobile_beads ):
			bead.keep_in_box(self.box_length)

	#-------------------------------------------------------------------------------

	def _initialize_pseudorandom_number_generation(self):

		if self.inp["seed"] is None:
			self.seed = np.random.randint(2**32 - 1)
		else:
			self.seed = self.inp["seed"]

		self.pseudorandom_number_generator = np.random.RandomState(self.seed)
		self.draw_count = 0

	#-------------------------------------------------------------------------------

	def _set_physical_constants(self):

		self.T = self.inp["T"]
		self.kBT = Boltzmann*self.T
		self.viscosity = self.inp["viscosity"]

	#-------------------------------------------------------------------------------

	def _set_ewald_summation_parameters(self):

		self.alpha = self.inp["ewald_alpha"]
		self.m_max = self.inp["ewald_real"]
		self.n_max = self.inp["ewald_imag"]

	#-------------------------------------------------------------------------------

	def _handle_bead_mobility(self):

		self.immobile_labels = self.inp["immobile_labels"]

		self.mobile_beads = []
		self.immobile_beads = []
		self.mobile_bead_indices = []
		self.immobile_bead_indices = []

		for i, bead in enumerate( self.beads ):
			if bead.label in self.immobile_labels:
				bead.mobile = False

		for i, bead in enumerate( self.beads ):
			if bead.mobile:
				self.mobile_beads.append(bead)
				self.mobile_bead_indices.append(i)
			else:
				self.immobile_beads.append(bead)
				self.immobile_bead_indices.append(i)

	#-------------------------------------------------------------------------------

	def _handle_bead_labels(self):

		self.labels = []
		self.mobile_labels = []

		for bead in self.beads:
			if bead.label not in self.labels:
				self.labels.append(bead.label)
			if bead.mobile and bead.label not in self.mobile_labels:
				self.mobile_labels.append(bead.label)

	#-------------------------------------------------------------------------------

	def _handle_external_force_restricted_to_region(self):

		self.is_external_force_region = False
		if "external_force_region" in self.inp.keys():
			self.is_external_force_region = True
			if "x" in self.inp["external_force_region"].keys():
				self.is_external_force_region_x = True
				self.Fex_region_x = self.inp["external_force_region"]["x"]
			else:
				self.is_external_force_region_x = False
			if "y" in self.inp["external_force_region"].keys():
				self.is_external_force_region_y = True
				self.Fex_region_y = self.inp["external_force_region"]["y"]
			else:
				self.is_external_force_region_y = False
			if "z" in self.inp["external_force_region"].keys():
				self.is_external_force_region_z = True
				self.Fex_region_z = self.inp["external_force_region"]["z"]
			else:
				self.is_external_force_region_z = False

	#-------------------------------------------------------------------------------

	def _prepare_region_dependent_external_force(self):

		for i, bead in enumerate(self.mobile_beads):
			if self.is_external_force_region_x:
				if bead.r[0] < self.Fex_region_x[0] or bead.r[0] > self.Fex_region_x[1]:
					self.F[3*i:3*i+3] = np.zeros(3)
					continue
			if self.is_external_force_region_y:
				if bead.r[1] < self.Fex_region_y[0] or bead.r[1] > self.Fex_region_y[1]:
					self.F[3*i:3*i+3] = np.zeros(3)
					continue
			if self.is_external_force_region_z:
				if bead.r[2] < self.Fex_region_z[0] or bead.r[2] > self.Fex_region_z[1]:
					self.F[3*i:3*i+3] = np.zeros(3)
					continue
			self.F[3*i:3*i+3] = self.Fex

	#-------------------------------------------------------------------------------

	def _initialize_force(self):

		self.Fex = np.array( self.inp["external_force"] )
		self.F = np.zeros( 3*len(self.mobile_beads) )
		self.E = 0.0
		self._handle_external_force_restricted_to_region()

	#-------------------------------------------------------------------------------

	def _initialize_interactions(self):

		self.interactions = set_interactions(self.inp, self.beads)

	#-------------------------------------------------------------------------------

	def _initialize_reactions(self):

		self.reactions = set_reactions(self.inp)

		self.end_simulation = False

	#-------------------------------------------------------------------------------

	def __str__(self):

		return 'simulation box'

	#-------------------------------------------------------------------------------
