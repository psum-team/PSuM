# Paraxial Magnetic Nozzle

A one-dimensional drift-kinetic particle-in-cell (PIC) application for an
electron–proton flow in a paraxial magnetic nozzle. It uses PSuM particle
containers, a variable-area Poisson solver with a floating asymptotic-potential
Robin outlet, and Nanbu Coulomb collisions. The model advances the parallel
velocity and the square of the perpendicular speed.

## Reference

> Wudi Luo et al., “Effect of Trapped-Electron Phase-Space Filling on Energy
> Conversion in a Paraxial Magnetic Nozzle Flow,” *Physics of Fluids*.

This application implements the PIC collisionality and localized-source scans
and the reference case for Fig. 5(b). It does not include the fluid–kinetic
calculations in Figs. 6 and 7. The homogeneous temperature-relaxation test in
Fig. 2 is [a separate case](../../test/particle_collision/coulomb_collision/paper_temperature_relaxation.cpp).

## Run

Configure and build the shared PSuM components using the
[repository build guide](../../docs/building_en.md) before building this application.
The target device must support FP64 and double-precision atomic addition.
From this directory:

```bash
make
ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=1 ./nozzle collision 100 smoke 200
```

`make` builds the CPU-only executable without starting a simulation. To build
the GPU-capable binary instead (AdaptiveCpp single-pass generic target; the
same binary runs on any visible backend, selected at runtime by
`ACPP_VISIBILITY_MASK`):

```bash
make nozzle-gpu    # or: make gpu
ACPP_VISIBILITY_MASK=cuda ./nozzle-gpu collision 100 smoke_gpu 200
```

To compile device code for one CUDA architecture directly, override
`ACPP_GPU_FLAGS` (see the Makefile), e.g.
`make nozzle-gpu ACPP_GPU_FLAGS=--acpp-targets=cuda:sm_89`.

Run with `PSUM_NOZZLE_PROFILE=1` to print per-phase timing
(deposit/poisson/push/collide/moments/birth/io) in ms/step at the end.

The 200-step run is a smoke test, not a steady-state test.

To run a production case, choose a mode and scan value from the table and give
a new output directory. Omit the optional step count to use the production
default for that mode. An explicit count must be a multiple of 10 between
10 and 3,000,000. Existing output directories are not overwritten.

```bash
ACPP_VISIBILITY_MASK=omp ./nozzle collision 1000 run_collision_1000
ACPP_VISIBILITY_MASK=omp ./nozzle source 0.05 run_source
```

All three cases default to 750,000 PIC steps with the same coarse PIC time
step (`dt = 5.9077651e-11 s`, about 44.308 µs), which reproduces the archived
physical durations. For nonzero `p`, the `collision` scan updates Coulomb
collisions every 25 PIC steps (`dt_coll = 1.4769413e-9 s`); `p = 0` disables
collisions. This configuration was checked against the archived PIC scan: the
physical collision interval and duration are nearly the same, although the PIC
step count and averaging windows differ. It is a reproduction setting, not a
collision-step convergence guarantee at the highest collisionalities. The
`source` scan injects 20 electron-proton pairs per PIC step, the same physical
ionization rate as five pairs per step at the finer legacy step
(`dt = 1.4772128e-11 s`, 3,000,000 steps). An explicit step count is still
accepted (a multiple of 10, at most 3,000,000).

| Mode and scan value | Setup |
| --- | --- |
| `collision p` | No downstream source; `p = 0, 10, 100, 1000, 1e5, 1e6, 5e6, 1e7, 1e8`. The archived density multiplier `p` gives a reference collisionality of approximately `4.8e-4 × p`. Domain: −0.1 to 0.8 m, 2,344 cells. |
| `source x` | Collisionless; source centers at `x = 0, 0.05, 0.10, 0.15` m, corresponding to `x/x_R = 0, 0.0417, 0.0833, 0.125`. 20 electron–proton pairs per step (same physical rate as five pairs per legacy finer step); axial Gaussian width 0.03 m, truncated to the domain. Domain: −0.15 to 1.2 m, 3,517 cells. |
| `reference 0` | Fig. 5(b) reference case: 300/30 eV electron/ion reference temperatures, −1,300 V initial asymptotic potential, domain −0.6 to 1.8 m. |

The two scans use 30/3 eV electron/ion reference temperatures, a reference
density of 5 × 10¹⁵ m⁻³, an initial asymptotic potential of −130 V, and a
magnetic expansion ratio of 200. The particle weight is set using 10,000
macroparticles per cell at the reference density; this is not the measured
steady-state particle count per cell.

## Output and post-processing

| File | Contents |
| --- | --- |
| `case.txt` | Case settings and numerical scales. |
| `history.csv` | Particle counts and asymptotic potential every 100 steps and at the final step. |
| `fields_<step>.mas` | Cell-centered magnetic field, flux-tube area, averaged potential, and species moments. Samples are taken every 10 steps; windows are written every 200,000 steps and at the final step. |
| `phi_probes.mas` | Potential at 19 axial nodes for the last 20,000 steps or the entire run if shorter. Written at the end. |
| `particles.mas` | Final electron and ion groups, including position, parallel velocity, squared perpendicular speed, source tag, and random seed. This is a diagnostic snapshot, not a restart checkpoint. |

Set up the repository's [pypsum reader](../../pypsum/load_python_module_en.md)
and install Matplotlib in the same Python environment. From this directory:

```bash
source ../../.pypsum_venv/bin/activate
python postprocess.py smoke --plot smoke/profiles.png
```

The script reads the final MAS files via `pypsum.MasFile`. It generates axial
profiles, phase-space plots, probe spectra, and polytropic fits. Multiple case
directories can be given in one call. The default downstream cut uses
`B_max/B = 17` (`--ratio`); the Fig. 5(b) reference case uses a fixed cut at
0.8 m.

## Main results

For comparison with the paper, first check the particle counts and asymptotic
potential histories. Then compare the steady-state axial profiles, thrust and
efficiency, and the occupation of the trapped region using matched averaging
windows and velocity scales.

The outlet discretization uses the full domain length, as in the archived PIC
source; the manuscript writes the Robin length as `x_R`. This distinction,
as well as differences in collision pairing, random number sequences, and
floating-point reductions, should be accounted for when comparing results.
A smoke test does not establish steady-state agreement.
