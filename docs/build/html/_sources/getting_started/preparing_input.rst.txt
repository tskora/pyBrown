.. _preparing-input:

Preparing input
----------------

Input for ``pyBrown`` consists of two text files:

- ``.str`` -- providing initial configuration of beads and their properties,
- ``.json`` -- providing simulation parameters.

Below we ellaborate on their structure and meaning.

.. note::
    Consult :ref:`units` used in ``pyBrown`` before writing ``.str`` and ``.json`` files.

``.str`` file
**************

Define each bead with a ``sub`` record, then add ``bond``, ``angle`` and
``dihe`` records as needed. Use a unique integer ID for each bead.

Subunit
^^^^^^^^

``sub label index x y z a q 2r ε m``

Only the ``sub`` string has to be identical in every bead-defining line. All the other entries should be replaced with values specific to a given type of bead. Below their meanings are explained:

- ``label`` -- label (name) of the bead (``string``)
- ``index`` -- an unique number assigned to the bead (``int``)
- ``x y z`` -- ``x``, ``y`` and ``z`` cartesian coordinates of the bead center (``float``, *Å*)
- ``a`` -- the hydrodynamic radius of the bead (``float``, *Å*)
- ``q`` -- the signed charge of the bead (``float``, *e*). The built-in
  electrostatic force is off until you enable :ref:`debye-huckel`.
- ``2r`` -- double the hard-core (Lennard-Jones) radius (``float``, *Å*).
  This is also the material diameter for :ref:`colloid`.
- ``ε`` -- Lennard-Jones energy parameter in the selected energy unit
- ``m`` -- mass field, parsed as a number and unused by the integrator

See :func:`pyBrown.input.read_str_file` for the fields retained by the integrator.

Bond
^^^^^

``bond index1 index2 r0 rmax k``

Only the ``bond`` string has to be identical in every bond-defining line. All the other entries should be replaced with values specific to a given pair of beads. Below their meanings are explained:

- ``index1 index2`` -- indices of the beads connected with the bond (see above) (``int``)
- ``r0`` -- equilibrium distance between the beads (``float``, *Å*)
- ``rmax`` -- maximal possible distance between the beads (``float``, *Å*) **NOT IMPLEMENTED YET, just write any number**
- ``k`` -- bond force constant in the selected energy unit per Å²

For each bonded pair the energy is incremented by a harmonic term:

.. math::
    E = \frac{1}{2} k ( r - r_0 )^2 .

.. todo::
    For now only harmonic bond works. In future implement more general bonded potential allowing for setting the max bond lengths.

Angle
^^^^^^

The second bead ``j`` is the vertex. Both forms take an equilibrium
angle ``theta0`` in degrees. The second field selects the potential.

.. code-block:: text

   angle angle i j k theta0 K
   angle cos   i j k theta0 K

* ``angle angle`` uses :math:`U=K(\theta-\theta_0)^2/2` with angles in
  radians and ``K`` in energy per radian squared.
* ``angle cos`` uses :math:`U=K(\cos\theta-\cos\theta_0)^2/2` with
  ``K`` in energy units. See :ref:`cosine-angle` for the conversion
  between local stiffnesses and a runnable three-bead example.

Dihedral
^^^^^^^^

The four IDs define an ordered torsion about the central bond ``j-k``.
Use one line per term. Terms on the same quartet add together.

.. code-block:: text

   dihe angle    i j k l phi0 K
   dihe cos      i j k l K n sign
   dihe periodic i j k l K n delta

``phi0`` and ``delta`` are in degrees. The last field of ``dihe cos`` is
the cosine of the phase, either +1 or −1. See :ref:`dihedrals` for the
equations, units and a complete example.

``.json`` file for ``BD.py``
*****************************

Simulation parameters are provided in a standard `JSON <https://www.json.org/json-en.html>`_ data format. It consists of multiple lines in a form of ``keyword: value`` pairs enclosed by a curly bracket. Some keywords are obligatory, but a majority is not -- for them default values will be loaded, if needed. ``pyBrown`` will inform you if it does not recognize some keywords in input ``.json`` file.

The complete list of keywords is provided below.

Input/Output
^^^^^^^^^^^^^

- ``"input_str_filename": string`` -- the name of the input ``.str`` file (*see above*), **required**
- ``"output_xyz_filename": string`` -- the name of the output ``.xyz`` file to which ``pyBrown`` writes the trajectory, **required**
- ``"output_enr_filename": string`` -- the name of the output ``.enr`` file to which ``pyBrown`` writes the energy
- ``"output_rst_filename": string`` -- the name of the binary ``.rst`` file from which ``pyBrown`` can restart simulation
- ``"filename_range": [int, int]`` -- provided that all your input and output files have names of a following form: ``"name_{}.str``, ``name_{}.xyz`` etc., ``pyBrown`` will iteratively substitute numbers from filename range instead of ``{}``, resulting with sequence of runs for consecutive jobs,

.. note::
    
    If for example input file looks in a following way:
    
    .. code:: JSON

        {
            "input_str_filename": "test_{}.str",
            "output_xyz_filename": "test_{}.xyz",
            "output_rst_filename": "test_{}.rst",
            "filename_range": [1, 3],
            "some_other_keywords": "some values"
        }

    then ``pyBrown`` will load ``test_1.str``, run the simulation writing restart to ``test_1.rst`` and trajectory to ``test_1.xyz``. After completing, it will load ``test_2.str`` and write to ``test_2.rst`` and ``test_2.xyz``. After completing the second job, ``pyBrown`` will end the run. If we swap "filename_range" value for ``[1, 11]`` 10 jobs will be ran consecutively.

.. warning::

    If you use ``"filename_range"`` keyword and manually set ``"seed"`` keyword, seed will be **the same** for all jobs.

- ``"xyz_write_freq": int`` -- the frequency of writing to the ``.xyz`` file (every ... timesteps), default: ``1``
- ``"enr_write_freq": int`` -- the frequency of writing to the ``.enr`` file (every ... timesteps)
- ``"rst_write_freq": int`` -- the frequency of writing to the ``.rst`` file (every ... timesteps)

- ``"debug": boolean`` -- switching on/off the debug printout, default: ``false``
- ``"verbose": boolean`` -- switching on/off the verbose printout, default: ``false``
- ``"progress_bar": boolean`` -- switching on/off the progress bar, default: ``false``

Simulation box
^^^^^^^^^^^^^^^

- ``"box_length": float`` -- length of the cubic simulation box (*Å*), **required**

.. todo::
    Turning on and off periodic boundary conditions would be nice.

- ``"ewald_alpha": float`` -- dimensionless Ewald splitting parameter :math:`\alpha`, default :math:`\sqrt{\pi}`
- ``"ewald_real": int`` -- real-space lattice cutoff
- ``"ewald_imag": int`` -- reciprocal-space lattice cutoff

For Beenakker, both cutoffs default to 3. A cutoff of :math:`m` includes
indices from :math:`-m` to :math:`m` on each axis. The splitting parameter
in inverse length units is :math:`\xi=\alpha/L`. For Smith, both cutoffs
default to 0 and bound the sum of the three absolute index values.
Explicit cutoffs override these defaults. Increase both cutoffs to check
convergence, especially when changing :math:`\alpha`.

Forces
^^^^^^^

- ``"energy_unit": string`` -- units in which energy and force (in case of force it is that unit per angstrom) are provided in input files, options: ``"joule"``, ``"kcal/mol"``, ``"eV"``, default: ``"joule"``
- ``"lennard_jones_6": bool`` -- switching on/off the Lennard-Jones :math:`\propto r^{-6}` attraction between beads (multiplicative coefficients and Lennard-Jones radii of every bead are defined in ``.str`` input file, see :ref:`preparing-input`), default: ``false``
- ``"lennard_jones_12": bool`` -- switching on/off the Lennard-Jones :math:`\propto r^{-12}` repulsion between beads (multiplicative coefficients and Lennard-Jones radii of every bead are defined in ``.str`` input file, see :ref:`preparing-input`), default: ``false``
- ``"lennard_jones_cutoff": object`` -- see :ref:`lj-cutoffs` for the
  ``truncate``, ``shift`` and ``switch`` methods in Å or multiples of the
  mixed LJ diameter. Omit this option for LJ without a cutoff.
- ``"wca": bool`` -- enable :ref:`wca` with its automatic pair cutoff.
  Leave both LJ switches off when using WCA. The default is ``false``.
- ``"lj_gauss": object`` -- add a Gaussian barrier to the full 12–6 LJ
  potential. Specify its height, center and width as in :ref:`lj-gauss`.
  Use ``lj_gauss.cutoff`` for a finite range and leave the LJ switches off.
- ``"colloid": object`` -- enable :ref:`colloid` for solid spheres with a
  common Hamaker constant and optional repulsion. Omit for ordinary runs.
  Use ``colloid.cutoff`` for a finite center distance in Å.
- ``"debye_huckel": object`` -- add :ref:`debye-huckel` using the charges
  in ``sub``. Specify ``relative_permittivity`` and either ``debye_length`` in Å
  or ``kappa`` in inverse Å. An optional ``debye_huckel.cutoff`` applies
  only to electrostatics. This term can run alone or alongside any one
  of the built-in pair models above.
- ``"verlet_skin": float`` -- optional buffer in Å for :ref:`verlet`.
  A positive value enables lists for hard-sphere checks, WCA and finite-range
  LJ, LJ-Gauss, colloid and electrostatic forces. Zero (the default)
  keeps the full pair scan.
- ``"lennard_jones_alpha": float`` -- prefactor for LJ and WCA. In
  :ref:`lj-gauss` it multiplies the LJ term alone.
  At the default ``4.0``, the mixed well depth equals the depth of the
  full LJ potential or the WCA energy at the mixed LJ diameter.
- ``"custom_interactions": bool`` -- switching on/off reading of energy and force from custom external file, default: ``false``
- ``"custom_interactions_filename": string`` -- the name of the input ``.py`` file from which custom expressions for energy and force are loaded
- ``"auxiliary_custom_interactions_keywords": {}`` -- extra parameters for the custom energy and force
- ``"external_force": [float, float, float]`` -- external force experienced universally by all beads, default: ``[0.0, 0.0, 0.0]``

Propagation
^^^^^^^^^^^^

- ``"dt": float`` -- the timestep (*ps*), **required**
- ``"number_of_steps": int`` -- the total number of simulation steps, **required**
- ``"propagation_scheme": option`` -- propagation algorithm for the trajectory generation, options: ``"ermak"``, ``"midpoint"``, default: ``"ermak"``
- ``"m_midpoint": int`` -- inverse of a fraction of the time step made in a prediction part of midpoint algorithm (setting to ``2`` means that half of a time step will be made in a prediction part), default: ``100``
- ``"check_overlaps": boolean`` -- whether to check overlaps in every simulation step, default: ``true``
- ``"collision_method": string`` -- choose ``"resample"`` (default) or
  ``"reflect"`` for :ref:`sphere-reflections`.
- ``"overlap_treshold": float`` -- extra separation in Å, default ``0.0``.
  When overlap checks are enabled, a pair overlaps if its nearest-image
  center distance is less than or equal to :math:`a_i + a_j` plus this value.
  For example, ``0.001`` requires a surface gap greater than 0.001 Å.
  Bonded pairs and pairs of two immobile beads are excluded.
  With ``verlet_skin`` set to a positive distance, :ref:`verlet` apply
  to both collision methods, including runs without pair forces.

.. warning::

    If you turn on lubrication interactions, ``"overlap_treshold"`` should be slightly larger than ``0.0`` because small separations will lead to very small eigenvalues of diffusion matrix, and consequently to breakdown of the Choleski decomposition.

- ``"max_move_attempts": int`` -- maximum number of trials in ``resample``
  or collisions per path in ``reflect`` (predictor and full step separately).
  Default ``1000000``. Exceeding the limit stops the run.
- ``"immobile_labels": [string, ..., string]`` -- label of beads which are to be immobile in simulation, default: ``[]``
- ``"seed": int`` -- seed for pseudorandom number generation algorithm, default ``np.random.randint(2**32 - 1)``

.. _sphere-reflections:

Hard-sphere collisions
^^^^^^^^^^^^^^^^^^^^^^

Both ``BD.py`` and ``BD-NAM.py`` accept ``"collision_method": "resample"``
(default) and ``"collision_method": "reflect"``. Rebuild and reinstall
``libpyBrown`` together with the Python modules when upgrading. To try
reflections with lubrication, merge the following fields into your input.

.. code-block:: json

   {
       "collision_method": "reflect",
       "check_overlaps": true,
       "overlap_treshold": 0.001,
       "hydrodynamics": "rpy_smith_lub",
       "propagation_scheme": "midpoint",
       "m_midpoint": 100
   }

``resample`` redraws the stochastic vector until the checked positions are
admissible. This conditions the step on acceptance and can deplete the
near-contact population. See `Szymczak and Ladd (2003), section III A
<https://doi.org/10.1103/PhysRevE.68.036704>`_ for the distinction between
repeated draws, staying at the initial position and specular reflection.

``reflect`` uses one Gaussian vector per step. The path follows the proposed
displacement to the first sphere contact, reflects the remaining part, then
searches again. This catches paths crossing a sphere even when the endpoint
is admissible. Periodic images, fixed spheres and the same bonded-pair
exclusions as ``check_overlaps`` are included. Geometric ties are processed
sequentially in bead order. The option requires ``"check_overlaps": true``.
The separate ``walls`` model is unsupported. Reaction checks keep their
original timing. A reflection does not trigger a reaction check at impact.

For a remaining displacement :math:`u`, let :math:`g` be the gradient of
the pair separation with respect to the mobile coordinates. Its only nonzero
blocks are the opposite unit normals of the two spheres, omitting any fixed
sphere. With the step-start diffusion matrix :math:`D`, the reflected
displacement is

.. math::

   u' = u - 2 Dg \frac{g^\mathsf{T}u}{g^\mathsf{T}Dg}.

For equal free diffusivities the two spheres exchange their normal
displacements. Unequal diffusivities weight the correction. With
hydrodynamic interactions (HI), other spheres can also move. See
`Scala, Voigtmann and De Michele (2007)
<https://doi.org/10.1063/1.2719190>`_ for event-driven hard spheres and
`Singer et al. (2008) <https://doi.org/10.1137/060663258>`_ for the
conormal direction at a flat boundary with constant anisotropic diffusion.

Both ``ermak`` and ``midpoint`` reflect the complete proposed displacement,
including any force contribution. When the midpoint predictor needs a
new diffusion matrix, it follows a separate reflected path. The corrected
step starts at the original configuration with the same noise. A constant
or frozen matrix needs no predictor.

.. warning::

   This is a finite-step approximation for curved surfaces, drift and
   multiple contacts. The extension to configuration-dependent HI is
   experimental. It freezes the reflection metric during the step.
   Lubrication can make the normal diffusivity change appreciably over
   one step. Use a small positive ``overlap_treshold`` with lubrication.
   Check the near-contact distribution and the observable of interest
   at decreasing ``dt``, initially rebuilding all HI matrices every step.
   Avoid inferring accuracy at long times from the absence of overlaps.

Hydrodynamic interactions
^^^^^^^^^^^^^^^^^^^^^^^^^^

Choose ``"hydrodynamics": "nohi"`` (the default) to disable hydrodynamic
interactions. The available RPY models are

- ``"rpy"`` and ``"rpy_lub"`` for the nearest image,
- ``"rpy_smith"`` and ``"rpy_smith_lub"`` for the original BD_BOX convention,
- ``"rpy_beenakker"`` and ``"rpy_beenakker_lub"`` for the periodic tensor of
  `Beenakker (1986) <https://doi.org/10.1063/1.451199>`_, Eqs. (4)–(6).

See :ref:`beenakker` for runnable inputs, the cutoff convention and a numerical
convergence check. Set ``"hydrodynamics": "rpy_beenakker_lub"`` and
``"propagation_scheme": "midpoint"`` in the input to include lubrication
and stochastic drift. All ``_lub`` modes require separated spheres.
Rebuild and reinstall ``libpyBrown`` to enable the Beenakker modes.

Beenakker assumes zero net force per cell. The implementation always omits
the zero wave vector, corresponding to a compensating background for a
nonzero total force. It supports unequal radii and replaces the free-space
part for overlapping pairs with the regularized RPY mobility.

- ``"m_midpoint": int`` -- the inverse of the timestep fraction made in the first stage of the midpoint propagation scheme
- ``"diff_freq": int`` -- the frequency of computing far field diffusion tensor (every ... timesteps), default: ``1``
- ``"lub_freq": int`` -- the frequency of computing near field resistance tensor and total diffusion matrix (every ... timesteps), default: ``1``
- ``"chol_freq": int`` -- interval in timesteps between scheduled updates of the noise factor, default: ``1``. Rebuilding the total diffusion matrix always updates the factor.
- ``"lubrication_cutoff": float`` -- cutoff for lubrication interactions expressed as a ratio of distance between bead surfaces and a sum of their hydrodynamic radii (:math:`s_\mathrm{cutoff} = \frac{r_{ij} - a_i - a_j}{a_i + a_j}`), default: ``1``

.. note::

    Both ``resample`` and ``reflect`` use a noise factor :math:`B` satisfying
    :math:`B B^\mathsf{T} = D` for the diffusion matrix at the start of each
    step. Without lubrication, ``diff_freq`` controls updates of :math:`D`.
    With lubrication, ``lub_freq`` controls these updates. Refreshing only
    the far field leaves the total diffusion matrix unchanged.

    For example, with ``rpy_smith_lub``, ``diff_freq=100`` and ``lub_freq=1``,
    pyBrown updates both :math:`D` and :math:`B` every step, even with
    ``chol_freq=100``. An independent ``chol_freq`` can request extra updates
    while :math:`D` is held fixed. When loading an older restart, pyBrown
    warns and rebuilds an inconsistent noise factor from the saved :math:`D`.

.. note::

    The cutoff is inclusive. At ``lubrication_cutoff=2`` a pair is
    included when the surface gap is at most twice the sum of its
    hydrodynamic radii. See :func:`pyBrown.diffusion.JO_R_lubrication_correction_matrix`
    for the resistance correction.

- ``"cichocki_correction": bool`` -- switching on/off the operation of removing collective movements of bead pairs from the lubrication correction, default: ''true''


Physical conditions
^^^^^^^^^^^^^^^^^^^^

- ``"T": float`` -- temperature (*K*), **required**
- ``"viscosity": float`` -- viscosity (*P*), **required**

Keyword blocks
^^^^^^^^^^^^^^^

Some more specific options are activated by keywords which are of ``JSON`` structure themselves. Such a keyword simultaneously turns on some functionality and specifies all the additional parameters regarding that functionality.

- ``"external_force_region": {...}`` -- restrict external force to the selected region of the box
   - ``"x": [float, float]`` -- ``x`` range defining the region
   - ``"y": [float, float]`` -- ``y`` range defining the region
   - ``"z": [float, float]`` -- ``z`` range defining the region

Online flux and regional concentration measurements have been removed.
Remove ``measure_flux`` and ``measure_concentration`` from new inputs and
compute these observables in postprocessing. Restarts with either measurement
active require the previous version. Physical walls are unaffected. For exact
flux under periodic boundaries, unwrapped coordinates or image counters may be
necessary; wrapped XYZ snapshots alone do not generally suffice.

``.json`` file for ``BD-NAM.py``
*********************************
