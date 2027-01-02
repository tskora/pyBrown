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

r"""Advance a periodic suspension by one Brownian or Stokesian dynamics step.

The integrator stores Cartesian components in bead order. For `N` mobile
beads, a displacement has length `3N`. The three entries for mobile bead
`i` occupy ``[3*i:3*i+3]``. A bead's position in this array can change
after a reaction. Its structure-file identifier stays the same.

At the beginning of a step the force and the thermal proposal use the
same diffusion matrix. With :math:`\xi` a vector of independent standard
normal variates, the uncorrected displacement is

.. math::

   \Delta q_0 = \frac{\Delta t}{k_\mathrm{B}T} D F
              + \sqrt{2\Delta t}\,B\xi,
   \qquad BB^\mathsf{T}=D.

The covariance :math:`2D\Delta t` describes the random part of this proposal.
Midpoint drift, rejection and reflection can all affect the accepted step.
See :ref:`integration-details` for the predictor and the matrix update order.
"""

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
from pyBrown.input import BEENAKKER_MODES, normalize_simulation_options, verlet_skin
from pyBrown.neighbor_list import OverlapList
from pyBrown.interactions import set_interactions, kcal_per_mole_to_joule, eV_to_joule
from pyBrown.output import timing
from pyBrown.plane import Plane
from pyBrown.reactions import set_reactions

#-------------------------------------------------------------------------------

_LUBRICATED = ("rpy_lub", "rpy_smith_lub", "rpy_beenakker_lub")
_SMITH = ("rpy_smith", "rpy_smith_lub")


class Box():
	"""Store beads, simulation options and the random stream for one trajectory.

	:param beads: Ordered list of :class:`~pyBrown.bead.Bead` instances. The
	    integrator updates the supplied objects in place. Use floating-point
	    coordinates and distinct bead IDs when defining bonds, angles or dihedrals.
	:param dict input_data: Simulation settings as used by the drivers. A direct
	    call needs a complete set of options for the selected model. The JSON
	    defaults in ``BD.py`` are applied by the driver.
	:raises AssertionError: The initial positions fail the enabled overlap check.
	:raises ValueError: The hydrodynamic model or collision settings are invalid.

	Lengths are in Å, time in ps, temperature in K and viscosity in poise.
	The force vector ``F`` is converted to J/Å for propagation. The interaction
	energy ``E`` remains in the selected output unit. See :ref:`units`.

	.. rubric:: State available during a run

	* ``mobile_beads`` and ``immobile_beads`` preserve the original order
	  within each group. ``mobile_bead_indices`` maps mobile rows back to
	  the full bead list.
	* ``D`` holds diffusion coefficients in Å²/ps. ``B`` is the lower
	  triangular noise factor. Both are length-``3N`` diagonals for ``nohi``
	  and dense ``(3N, 3N)`` matrices for hydrodynamic interactions (HI).
	  Dense matrices are initialized on the first step.
	* ``N`` stores the last normal vector. ``draw_count`` counts scalar
	  Gaussian draws, including those from discarded attempts.
	* ``end_simulation`` and, when triggered, ``which_reaction_happened``
	  let a reaction-driven simulation identify a stopping event.

	A saved box includes its random stream and matrix state. When an older
	restart couples a saved diffusion matrix to an inconsistent noise factor,
	loading emits a warning and rebuilds the factor before propagation.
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

		self._configure_overlap_list()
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
		"""Restore a saved trajectory and check the noise covariance once on load.

		Preserve a valid factor exactly so a restart uses the same mapping from
		Gaussian draws to Cartesian displacements. Reject incompatible historical
		output formats before the driver truncates trajectory files.
		"""

		# Pickle bypasses __init__. Check old restarts before any output is truncated.
		if state.get("is_flux", False) or state.get("is_concentration", False):
			raise ValueError("Online flux/concentration measurements were removed. "
			                 "Use the previous pyBrown version to resume this restart.")
		self.__dict__.update(state)
		self.inp = normalize_simulation_options(self.inp)
		# Old checkpoints may contain a force list but no hard-sphere list.
		self._configure_overlap_list()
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
		"""Rebuild bead groups, exclusions, forces and geometry after a reaction.

		The reaction objects retain their counters and random streams. A changed
		mobile index list forces a full HI update in :meth:`propagate`, even when
		the number of mobile beads stays the same.
		"""

		self._handle_bead_mobility()
		self._handle_bead_labels()

		self.hydrodynamics = self.inp["hydrodynamics"]
		if self.hydrodynamics == "nohi":
			self._compute_Dff_matrix()
			self._decompose_D_matrix()

		self._configure_overlap_list()
		if self.overlaps:
			self.connection_matrix = build_connection_matrix(self.beads)
			if self._check_overlaps():
				raise AssertionError('starting configuration contains overlaps')

		self._initialize_force()

		self._initialize_interactions()

		# Keep the existing reaction counters and random streams.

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

		if self._dense_force_geometry() or self.hydrodynamics != "nohi":
			if self.rij_is_needed: self._compute_rij_matrix()
			if self.rik_is_needed: self._compute_rik_matrix()

	#-------------------------------------------------------------------------------

	# @timing
	def propagate(self, dt, build_Dff = True, build_Dnf = True, cholesky = True):
		"""Advance the system by one timestep and wrap mobile coordinates into the cell.

		:param float dt: Positive timestep in ps.
		:param bool build_Dff: Recompute the far-field RPY mobility. Without
		    lubrication this also replaces the diffusion matrix used for the step.
		:param bool build_Dnf: Recompute the lubrication correction and the total
		    diffusion matrix using the available far field. Only ``_lub`` modes
		    consume this flag.
		:param bool cholesky: Request a noise-factor update even on a step with
		    frozen diffusion. A new total diffusion matrix always gets a new factor.
		:returns: ``None``. Positions, counters and the matrix cache change in place.
		:raises AssertionError: Resampling exhausts ``max_move_attempts``.
		:raises RuntimeError: Reflection cannot resolve a contact within the event limit.

		Reactions use the starting geometry. If the mobile set changes, the step
		rebuilds the required matrices before evaluating forces. The chosen
		propagator then uses either resampling or :ref:`sphere-reflections`.
		A cached matrix describes its last evaluation point, which may differ
		from the positions at the end of the step.

		The drivers translate ``diff_freq``, ``lub_freq`` and ``chol_freq`` into
		these three flags. For example, a lubricated calculation can update the
		far field every 100 steps and the near field every step. The total
		diffusion and noise factor then both change on every step.

		>>> import numpy as np
		>>> from pyBrown.bead import Bead
		>>> from pyBrown.box import Box
		>>> beads = [Bead([0., 0., 0.], 1.), Bead([3., 0., 0.], 1.)]
		>>> settings = dict(box_length=35., T=298., viscosity=0.01, seed=7,
		...     hydrodynamics="rpy_lub", lubrication_cutoff=2., cichocki_correction=True,
		...     propagation_scheme="midpoint", m_midpoint=100, immobile_labels=[],
		...     check_overlaps=True, overlap_treshold=0., max_move_attempts=1000,
		...     external_force=[0., 0., 0.], energy_unit="joule", custom_interactions=False,
		...     lennard_jones_6=False, lennard_jones_12=False, debug=False, verbose=False)
		>>> box = Box(beads, settings)
		>>> for step in range(3):
		...     box.propagate(1e-4, build_Dff=step % 100 == 0, build_Dnf=True,
		...                   cholesky=step % 100 == 0)
		...     np.testing.assert_allclose(box.B @ box.B.T, box.D, atol=1e-14)
		>>> box.D.shape, box.draw_count
		((6, 6), 18)
		"""

		if self.is_wall:
			self.crossed_wall = False

		# There is no previous diffusion matrix to reuse on the first HI step.
		if not hasattr(self, "D"):
			build_Dff = build_Dnf = True

		# Finite-range forces with a Verlet list read current positions directly.
		# Other forces and reactions always need current dense geometry, even
		# on steps when hydrodynamic matrices are reused.
		geometry_for_interactions = self._dense_force_geometry()
		if not geometry_for_interactions and self.interactions:
			self.rij = self.rik = None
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
		"""Apply the force displacement once and sample the thermal displacement.

		An unsuccessful trial undoes its noise increment and draws a new one.
		The initial force and diffusion stay fixed across attempts. This branch
		does not add the configuration-dependent midpoint correction.
		"""

		self._deterministic_step(dt)

		if self.is_wall:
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
		r"""Estimate the drift from a predictor using the same random vector as the full step.

		The trial position advances by :math:`\Delta q_0/m`, where
		:math:`m` is ``m_midpoint``. Only the requested hydrodynamic terms are
		reevaluated there. The initial matrix references are restored before
		the corrected move is completed. A rejected final configuration returns
		to the deterministic part of the predictor for the next draw.

		The argument ``cholesky`` is retained for compatibility. The predictor
		uses the initial noise factor and needs no second Cholesky factor of
		the diffusion matrix.
		"""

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
					continue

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
		"""Reflect a proposed displacement with the starting diffusion matrix.

		For midpoint with evolving diffusion, trace the predictor separately
		on copies of the coordinates. Evaluate its correction, restore the
		starting state and reflect the corrected full step from that state.
		When diffusion is frozen the correction vanishes and one path suffices.

		See :func:`pyBrown.bead.reflect_sphere_step` for the contact rule.
		"""
		deterministic = self._deterministic_displacement(dt)
		self._generate_random_vector()
		noise = self._stochastic_product()
		proposal = deterministic + math.sqrt(2 * dt) * noise

		def reflect(displacement):
			return reflect_sphere_step(
				self.beads, self.mobile_bead_indices, self.connection_matrix,
				self.box_length, self.inp["overlap_treshold"], displacement,
				self.D, self.inp["max_move_attempts"], self.overlap_list)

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
		r"""Return the force and thermal corrections to the original proposal.

		Let :math:`D_0=B_0 B_0^\mathsf{T}` be the starting diffusion matrix,
		:math:`D_*` the predictor value and :math:`z=B_0^{-\mathsf{T}}\xi`.
		Since :math:`D_0 z=B_0\xi`, a triangular solve with the original factor
		gives both products needed in the stochastic difference.

		.. math::

		   \delta q_F &= \frac{m\Delta t}{2k_\mathrm{B}T}(D_*-D_0) F,\\
		   \delta q_B &= \frac{m\sqrt{2\Delta t}}{2}(D_* z-B_0\xi).

		The force and Gaussian vector are held fixed. With fresh lubrication,
		:meth:`_solve_midpoint_resistance` computes the predictor products
		directly from :math:`R_*`. The returned pair contains displacements in Å.
		"""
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
		"""Solve the predictor resistance system for the noise vector and force.

		Use one positive-definite solve with two right-hand sides when a force
		is present. Check each residual against its own scale using the full
		matrix. Fall back to the general solver if the factorization or residual
		check fails. The starting resistance stays available for the full step.

		:returns: :math:`R_*^{-1}z` and :math:`R_*^{-1}F`. A zero force gives
		    a scalar zero for the second result and saves one solve.
		"""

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
		r"""Return :math:`\Delta t D F/(k_\mathrm{B}T)` in Å without changing the coordinates."""

		if self.hydrodynamics != "nohi":
			return dt / self.kBT * self.D @ self.F
		return dt / self.kBT * self.D * self.F

	def _deterministic_step(self, dt, mult = 1.0, displacement = None):
		"""Translate by a signed fraction of the full force increment, reusing it when supplied."""

		if displacement is None:
			displacement = self._deterministic_displacement(dt)
		FX = displacement * mult

		if self.inp["debug"]: print('DETERMINISTIC STEP\n')

		self._translate_beads(FX)

	#-------------------------------------------------------------------------------

	def _stochastic_product(self):
		"""Apply the current factor to the stored normal vector before time scaling."""

		if self.hydrodynamics == "nohi":
			return self.B * self.N
		return self.B @ self.N

	def _stochastic_step(self, dt, mult = 1.0, product = None):
		r"""Translate by a signed multiple of :math:`\sqrt{2\Delta t}\,B\xi` using the current draw."""

		if product is None:
			product = self._stochastic_product()
		BX = product * math.sqrt(2 * dt) * mult

		if self.inp["debug"]: print('STOCHASTIC STEP\n')

		self._translate_beads(BX)

	#-------------------------------------------------------------------------------

	def _translate_beads(self, vector):
		"""Apply successive Cartesian triples to mobile beads and record wall crossings."""

		for i, bead in enumerate( self.mobile_beads ):
			if self.is_wall:
				crossed_wall_now = bead.translate_and_check_for_plane_crossing( vector[3 * i: 3 * (i + 1)], self.planes )
				self.crossed_wall = self.crossed_wall or crossed_wall_now
			else: bead.translate( vector[3 * i: 3 * (i + 1)] )

		if self.inp["debug"]: print('translation vector: {}\n'.format(vector.tolist()))

	#-------------------------------------------------------------------------------

	def _generate_random_vector(self):
		"""Draw three standard normal variates per mobile bead and count every scalar."""

		self.N = self.pseudorandom_number_generator.normal(0.0, 1.0, 3 * len(self.mobile_beads))

		self.draw_count += 3 * len(self.mobile_beads)

		if self.inp["debug"]: print('random vector: {}\n'.format(self.N.tolist()))

	#-------------------------------------------------------------------------------

	# @timing
	def _compute_forces(self):
		"""Start with the external field, accumulate interactions and convert forces to J/Å.

		Interaction callbacks add to ``F``. Their summed potential energy ``E``
		stays in the requested energy unit and excludes the external field.
		"""

		self.E = 0.0

		self._prepare_external_force()

		for interaction in self.interactions:

			self.E += interaction.compute_forces_and_energy(mobile_beads = self.mobile_beads, pointers_mobile = self.rij, F = self.F, immobile_beads = self.immobile_beads, pointers_mobile_immobile = self.rik)

		if self.inp["energy_unit"] == "joule":

			pass

		elif self.inp["energy_unit"] == "kcal/mol":

			self.F = kcal_per_mole_to_joule(self.F)

		elif self.inp["energy_unit"] == "eV":

			self.F = eV_to_joule(self.F)

	#-------------------------------------------------------------------------------

	def _check_for_reactions(self):
		"""Evaluate reaction rules in order and refresh affected bead data when requested."""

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
		"""Initialize the force vector with the uniform or spatially restricted field."""

		if self.is_external_force_region:

			self._prepare_region_dependent_external_force()

		else:

			# JSON may supply integer zeros. Pair forces are accumulated in
			# place, so an integer buffer would discard fractional contributions.
			self.F = np.array(list(self.Fex)*len(self.mobile_beads), dtype=float)

	#-------------------------------------------------------------------------------

	def _configure_overlap_list(self):
		"""Use hydrodynamic sizes and input bead order independently of LJ forces."""
		skin = verlet_skin(self.inp)
		self.overlap_list = OverlapList(self.box_length, skin) if self.overlaps and skin else None

	def _check_overlaps(self):
		"""Check each attempted position, including the predictor and retries."""
		return check_overlaps(self.beads, self.box_length, self.inp["overlap_treshold"],
		                      self.connection_matrix, self.overlap_list)

	#-------------------------------------------------------------------------------

	def _dense_force_geometry(self):
		"""Keep pointer matrices for every consumer without a neighbor list."""
		return bool(self.reactions) or any(
			getattr(term, "verlet", None) is None for term in self.interactions)

	def _hydrodynamic_geometry_needed(self, build_Dff, build_Dnf):
		"""Return whether a requested matrix update needs fresh pair displacements."""

		return self.hydrodynamics != "nohi" and (
			build_Dff or (build_Dnf and self.hydrodynamics in _LUBRICATED))

	#-------------------------------------------------------------------------------

	# @timing
	def _compute_rij_matrix(self):
		"""Cache mobile-to-mobile periodic displacements in mobile bead order."""

		self.rij = compute_pointer_pbc_matrix(self.mobile_beads, self.box_length)

	#-------------------------------------------------------------------------------

	# @timing
	def _compute_rik_matrix(self):
		"""Cache displacements from each mobile bead to each fixed bead."""

		self.rik = compute_pointer_immobile_pbc_matrix(self.mobile_beads, self.immobile_beads, self.box_length)

	#-------------------------------------------------------------------------------

	# @timing
	def _compute_Dff_matrix(self):
		r"""Build the diagonal diffusion, the full RPY diffusion or the far-field resistance.

		For ``nohi`` each bead contributes the Stokes–Einstein coefficient
		:math:`k_\mathrm{B}T/(6\pi\eta a)` three times. The RPY kernels return
		mobility at unit viscosity. The scale :math:`10^{19}/\eta` accounts for
		Å, ps and poise when :math:`k_\mathrm{B}T` is expressed in joules.

		Without lubrication the result goes straight into ``D``. With lubrication
		this updates ``Mff`` and its inverse ``Rff`` only. The existing total
		diffusion remains valid until :meth:`_compute_Dtot_matrix` runs.
		"""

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
		"""Add the scaled two-body lubrication correction to the stored far-field resistance."""

		R = JO_R_lubrication_correction_matrix(self.mobile_beads, self.rij, self.lubrication_cutoff, self.cichocki_correction) * self.viscosity / 10**19 + self.Rff
		if self.inp["debug"]: print('total resistance matrix: {}\n'.format(R.tolist()))
		return R

	def _cholesky_from_resistance(self):
		r"""Construct the lower factor of :math:`D=k_\mathrm{B}T R^{-1}` in bead order.

		Let :math:`J` reverse the component order. Factor
		:math:`J R J=U^\mathsf{T}U` with upper triangular :math:`U`. Then
		:math:`B=\sqrt{k_\mathrm{B}T}\,J U^{-1}J` is lower triangular and
		maps each random component to the usual Cholesky displacement.

		:returns: The factor or ``None`` if the positive-definite factorization
		    fails and the caller should try a general inverse.
		"""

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
		r"""Combine far-field and pair resistance to obtain the total diffusion.

		.. math::

		   R = R_\mathrm{ff} + \Delta R_\mathrm{lub},\qquad
		   D = k_\mathrm{B}T R^{-1}.

		During propagation, ``cholesky=True`` constructs ``B`` directly from
		the resistance and forms ``D`` from that factor. On factorization failure
		the code tries a dense inverse and ordinary Cholesky decomposition.
		A standalone matrix calculation with ``cholesky=False`` leaves ``B``
		untouched and must not be used to draw a new step with an old factor.
		"""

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
		"""Compute the componentwise square root for diagonal diffusion or the dense lower factor."""

		if self.hydrodynamics == "nohi":

			self.B = np.sqrt( self.D )

		else:

			self.B = np.linalg.cholesky(self.D)

			if self.inp["debug"]: print('decomposed diffusion matrix: {}\n'.format(self.B.tolist()))

	#-------------------------------------------------------------------------------

	def _keep_beads_in_box(self):
		"""Wrap each mobile position after the complete proposal has been accepted."""

		for i, bead in enumerate( self.mobile_beads ):
			bead.keep_in_box(self.box_length)

	#-------------------------------------------------------------------------------

	def _initialize_pseudorandom_number_generation(self):
		"""Create the per-box random stream, recording the actual seed for reproducibility."""

		if self.inp["seed"] is None:
			self.seed = np.random.randint(2**32 - 1)
		else:
			self.seed = self.inp["seed"]

		self.pseudorandom_number_generator = np.random.RandomState(self.seed)
		self.draw_count = 0

	#-------------------------------------------------------------------------------

	def _set_physical_constants(self):
		"""Read temperature in K and viscosity in poise and compute thermal energy in J."""

		self.T = self.inp["T"]
		self.kBT = Boltzmann*self.T
		self.viscosity = self.inp["viscosity"]

	#-------------------------------------------------------------------------------

	def _set_ewald_summation_parameters(self):
		"""Store the dimensionless splitting parameter and real and reciprocal cutoffs."""

		self.alpha = self.inp["ewald_alpha"]
		self.m_max = self.inp["ewald_real"]
		self.n_max = self.inp["ewald_imag"]

	#-------------------------------------------------------------------------------

	def _handle_bead_mobility(self):
		"""Apply fixed-label constraints and rebuild both index maps in input order."""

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
		"""Collect distinct labels in order of first appearance for each relevant population."""

		self.labels = []
		self.mobile_labels = []

		for bead in self.beads:
			if bead.label not in self.labels:
				self.labels.append(bead.label)
			if bead.mobile and bead.label not in self.mobile_labels:
				self.mobile_labels.append(bead.label)

	#-------------------------------------------------------------------------------

	def _handle_external_force_restricted_to_region(self):
		"""Record which Cartesian axes restrict the applied force and their bounds."""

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
		"""Set the external force on beads inside all specified closed intervals and zero it elsewhere."""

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
		"""Allocate one force triple per mobile bead and reset the interaction energy."""

		self.Fex = np.array( self.inp["external_force"] )
		self.F = np.zeros( 3*len(self.mobile_beads) )
		self.E = 0.0
		self._handle_external_force_restricted_to_region()

	#-------------------------------------------------------------------------------

	def _initialize_interactions(self):
		"""Collect force and energy callbacks for the configured model and current topology."""

		self.interactions = set_interactions(self.inp, self.beads)

	#-------------------------------------------------------------------------------

	def _initialize_reactions(self):
		"""Create reaction rules and reset the simulation stop flag."""

		self.reactions = set_reactions(self.inp)

		self.end_simulation = False

	#-------------------------------------------------------------------------------

	def __str__(self):

		return 'simulation box'

	#-------------------------------------------------------------------------------
