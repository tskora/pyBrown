# pyBrown

Brownian and Stokesian dynamics simulation software.
Copyright &copy;2021- Tomasz Skóra [tskora@ichf.edu.pl](mailto:tskora@ichf.edu.pl)

## Features

- [x] Brownian dynamics w/o hydrodynamic interactions
- [x] Brownian dynamics w hydrodynamic interactions
- [x] Stokesian dynamics
- [x] immobile beads
- [x] harmonic bonds, harmonic and [cosine angles](https://tskora.github.io/pyBrown/build/html/getting_started/cosine_angle.html), [harmonic and periodic dihedrals](https://tskora.github.io/pyBrown/build/html/getting_started/dihedrals.html), Lennard-Jones with [optional cutoffs](https://tskora.github.io/pyBrown/build/html/getting_started/lj_cutoff.html), [WCA repulsion](https://tskora.github.io/pyBrown/build/html/getting_started/wca.html) and custom interactions
- [x] [Lennard-Jones–Gauss](https://tskora.github.io/pyBrown/build/html/getting_started/lj_gauss.html) with a tunable repulsive barrier beyond the attractive well and a short-range attraction, longer-range repulsion (SALR) example
- [x] [colloidal spheres](https://tskora.github.io/pyBrown/build/html/getting_started/colloid.html) with Hamaker attraction and either leading small-gap or exact volume-integrated LJ repulsion
- [x] [Debye–Hückel electrostatics](https://tskora.github.io/pyBrown/build/html/getting_started/debye_huckel.html) with signed bead charges, an independent cutoff and optional superposition with WCA, LJ, LJ-Gauss or colloidal spheres
- [x] optional [Verlet neighbor lists](https://tskora.github.io/pyBrown/build/html/getting_started/verlet.html) for hard-sphere overlap checks, reflections, WCA and finite-range LJ, LJ-Gauss, colloid and electrostatic forces (`verlet_skin` in Å, off by default)
- [ ] bead chemistry
- [ ] various propagation schemes (EM, IGT, ...)

## Quick start

To compile, type following commands in a terminal:

```shell
$ ./configure --prefix=DIR --with-lapack=LAPACK_LIBS
```
where ``DIR`` is the installation directory (``/usr/local`` by default) 
and ``LAPACK_LIBS`` is lapack libraries to use (e.g. ``--with-lapack="-l lapack"``).

Then proceed with:

```shell
$ make
$ make install
```

To ensure that all needed ``python`` are accessible on your computers, you can run:
```shell
$ pip3 install -r requirements.txt
```

If you want tests, go to directory ``src/bdsim/tests`` and type:

```shell
$ make test
```

## API documentation

The [published manual](https://tskora.github.io/pyBrown/) is rebuilt on
every push to `master`. The **Publish Sphinx documentation** workflow
tests the examples before updating `gh-pages` and verifies the
[published revision](https://tskora.github.io/pyBrown/build/html/revision.txt).
You can also rerun it from the Actions tab on `master`.

To build locally, make `libpyBrown` visible to the dynamic loader and use
a separate documentation environment. From the repository root, run

```shell
python3.12 -m venv .venv-docs
source .venv-docs/bin/activate
python -m pip install -r docs/requirements.txt
make -C docs check
```

Open `docs/build/html/index.html`. Sphinx reads the Python docstrings
and the annotated sections of the C sources. The check fails on missing
API descriptions, unresolved internal references or failing examples.
For a PDF build, install XeLaTeX and latexmk and run `make -C docs latexpdf`.

## Optional OpenMP acceleration

For a GCC build, enable `-fopenmp` at both compilation and linking of the
C library. Builds without OpenMP remain supported and use the serial kernels.
On a single Slurm task with multiple allocated CPUs, for example four, set:

```shell
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

Set `--cpus-per-task=4` in the Slurm submission to request those CPUs.
The lubrication kernel uses a serial path for small systems; in the parallel
path, pair contributions are evaluated independently and summed in the
original order. The Smith and Beenakker kernels distribute triangular rows cyclically.
Benchmark the thread count on your system: more threads need not be faster.

## Periodic RPY hydrodynamics

Set `"hydrodynamics": "rpy_beenakker"` for the periodic Rotne-Prager-Yamakawa
mobility or `"hydrodynamics": "rpy_beenakker_lub"` to include the existing
lubrication correction. Rebuild and reinstall `libpyBrown` when upgrading.
The existing `rpy_smith` and `rpy_smith_lub` modes retain their BD_BOX formulas.

The Beenakker modes implement [Beenakker (1986), Eqs. (4)–(6)](https://doi.org/10.1063/1.451199)
with the zero wave vector omitted. They default to `ewald_alpha` = √π,
`ewald_real` = 3 and `ewald_imag` = 3. Each cutoff bounds the absolute value
of **each** lattice index. Smith bounds the sum of absolute indices. Explicit
cutoffs, including zero, are respected. Check convergence when changing these
parameters.

## Hard-sphere reflections

Set `"collision_method": "reflect"` with `"check_overlaps": true` to reflect
the unused part of each step at the first sphere contact and continue
through subsequent collisions. The default `"resample"` retains the original
redraw algorithm. Rebuild and reinstall `libpyBrown` when upgrading.

Reflections support `ermak`, `midpoint` and all existing hydrodynamics modes.
They exclude bonded pairs and cannot be combined with `walls`. The extension
to configuration-dependent diffusion is experimental. With lubrication use a
small positive `overlap_treshold` and check time-step convergence near
contact. See [Hard-sphere collisions](docs/source/getting_started/preparing_input.rst#hard-sphere-collisions)
for the algorithm, noise refresh rules and limitations.

## Stochastic drift

For lubricated dynamics with stochastic drift, choose `"propagation_scheme": "midpoint"`.
The explicit finite-difference diagnostic has been removed. Older inputs and
restarts with `"divergence_term": false` still work. An enabled diagnostic
raises an error before simulation output is modified.

## Trajectory analysis

Flux through planes and regional particle counts are postprocessing observables,
not part of the integrator. The legacy `measure_flux` and
`measure_concentration` input blocks are rejected before output is modified;
remove them from new simulation inputs. Restarts with either measurement
active require the previous pyBrown version. Restarts without these measurements
remain compatible. Physical `walls` and energy output remain supported.
Regional counts can be computed from saved XYZ frames; divide by the region
volume for number concentration. Exact net flux under periodic boundaries may
require unwrapped trajectories or image counters; sparsely saved wrapped XYZ
frames do not in general contain sufficient information.

## Example input

```json
{
	"input_str_filename": "test_{}.str",
	"output_xyz_filename": "test_{}.xyz",
	"output_rst_filename": "test_{}.rst",
	"filename_range": [1, 2],
	"number_of_steps": 100000,
	"xyz_write_freq": 1000,
	"rst_write_freq": 100,
	"dt": 1.0,
	"T": 293.15,
	"viscosity": 0.01005,
	"box_length": 750.0,
	"hydrodynamics": "nohi",
	"seed": 0,
	"progress_bar": false
}
```

## Units

| Physical property | Units |
|---|---|
| Temperature | kelvin (*K*) |
| Viscosity | poise (*P*) |
| Time | picosecond (*ps*) |
| Distance | angstrom (*Å*) |

You can choose the energy units by ``"energy_unit"`` keyword in input ``.json`` file. Default is "joule" (*J*), other options are "kcal/mol" (kilocalorie per mol, *kcal/mol*) and "eV" (electronvolt, *eV*). Force unit is then energy unit per angstrom.

## Authors

The following people contributed to the development of ``pyBrown``.

- Tomasz Skóra -- **creator, lead developer** (contact: tskora@ichf.edu.pl)

- Svyatoslav Kondrat aka valiska (contact: valiska@gmail.com)

  - ``automake`` configuration and overall project structure,
  - tools for trajectory analysis (``average-me.py``, ``average-mexp.py``).

## Contribute

## License
