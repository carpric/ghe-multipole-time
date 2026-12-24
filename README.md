# A time-domain multipole expansion for ground heat exchangers under changing groundwater velocity

This repository contains the implementation and verification data for the method described by Carlos Prieto (2026) in [arXiv:2612.39099](https://arxiv.org/abs/2612.39099). The [manuscript (PDF)](manuscript/Prieto-2026-Time-Domain-Multipoles.pdf) is also available in this repository.

The time-domain solution couples transient multipoles in the grout to a radial spectral expansion in the unbounded ground. When groundwater speed or direction changes, the solver projects the ground temperature at the instant of the change onto the modes of the next flow interval. The resulting coefficients carry the thermal history into the calculation of the wall heat flux and the ground temperature field. Independent finite-element (FE) calculations provide the reference temperatures and fluxes.

## Installation and examples

Use Python 3.11 and a C++17 compiler available as `c++`. The radial evaluators compile into a temporary directory when needed. The commands below target macOS or Linux (including WSL).

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
```

The two examples illustrate how to specify a new exchanger and operating schedule. Both use different pipe layouts from those in the paper and run to dimensionless time τ = 0.5.

- [Single U-tube](examples/single-u.json). Groundwater turns 60° as Pe increases from 0.25 to 0.5. Heat injection then changes to extraction.
- [Parallel U-tubes](examples/parallel-u.json). Two branches carry 45% and 55% of the circulating fluid flow under steady groundwater flow.

```sh
python run_case.py examples/single-u.json --out results/my-exchanger
python run_case.py examples/parallel-u.json --out results/my-parallel-exchanger
```

To reproduce the paper’s results, run `python reproduce.py assess --plots` using the saved histories or `python reproduce.py all --plots` to repeat the calculations from the physical inputs. The [parallel U-tube study](#parallel-u-tubes) uses a 35/65 flow split.

### Specifying a new case

Edit a copy of either example. Each pipe row specifies x, y, outer radius and Robin length β in borehole-radius units. The zero-based supply/return pairs and positive fractions define a parallel circuit. The conductivity and diffusivity ratios both use grout divided by ground. The dimensionless circuit drop χ fixes the supply–return difference for a single U-tube at unit total injection. Temperatures are normalized by q′₀/k_s for reference line load q′₀. The circuit parameter is χ = k_s H/(ṁ c_p). Time is measured in units of R_b²/α_s.

The Robin length is β_j = 2π k_g E_j R_j/R_b for pipe resistance E_j per unit length.

Each groundwater row gives the interval start, Pe and bearing in degrees counterclockwise from +x. Each load row gives the interval start and signed load relative to q′₀. Both schedules start at zero. An interval with Pe = 0 gives conduction. `max_step` sets the largest time panel. `resolution` selects coarse, fine or extra spectral resolution. Run a refinement for new conditions. In particular, inspect the temperature at the radial overlap edge in `transfer.json` after long preheating. For reversals after 20 or 50 diffusion times, use the dedicated [late-reversal calculation](#duration-of-heating-before-reversal). It resolves the longer plume before the turn. The general case runner retains its fixed overlap grid.

The solver writes leg and probe temperatures to `temperatures.csv` and the angular distribution of wall heat flux to `wall-flux.csv`. The startup row gives the right limit at zero. Each subsequent endpoint records the load on the interval just completed. Ground probes lie outside the borehole. The fixed-flow studies also reconstruct the grout field.

## Ground temperature and heat flux

The [spectral propagator](studies/flow_turns/spectral.py) advances each angular mode and decay rate in physical time. For a specified wall trace, the modal coefficient at lag `u` is

$$
C_m(\eta,u) = e^{-\eta u} \widehat g_m(\eta)
              + \int_0^u e^{-\eta(u-v)} b_m(v)\,dv .
$$

The initial coefficient represents heat present when the velocity interval begins. The wall trace is determined jointly with the grout and fluid circuit on each time panel. At a velocity change the solution projects the physical ground temperature onto the new flow modes. Setting Pe to zero reduces the angular expansion to Fourier harmonics. The unbounded ground has no imposed outer wall.

The modal evolution is analytical. The implementation truncates the angular series, evaluates radial functions and spectral integrals numerically, and solves the boundary system on time panels. Real spectral quadrature gives the wall response. A deformed contour evaluates the same spectrum for propagation of the inherited field and for ground probes. The fixed-velocity benchmarks also evaluate the [open radial measure](studies/radial_measure/measure.py) directly.

## Reproduce the calculations

`python reproduce.py assess` recalculates errors and contrasts from the bundled numerical trajectories, including the reference mesh refinements. It also exports spatial maps and curve coordinates into `results/from-records/plot_data/`, and a signed-load comparison PDF into `results/from-records/signed_load/`. The late-reversal plots and tables are written to `results/from-records/late_reversals/`. The radial curves in this route use the stored spectral samples. The command checks the wall-flux decomposition and agreement of the low-speed-first return and wall flux with the equivalent eastward control. It writes projection and heat-balance checks to `diagnostics.csv`.

`python reproduce.py all` runs the solvers and FE references from physical inputs, then applies the same assessments to the new arrays under `results/recalculated/`. For a single study use `python reproduce.py <topic>`. Use `--out PATH` for an isolated output directory. The full calculations include fresh FE solves and take longer than replaying the records. A topic command writes its own study outputs. The full plot data are exported by `assess` or `all`.

Add `--plots` to either command to write all twelve quantitative plots under `plots/`. The editable PGFPlots files use the adjacent `plot_data/` directory. The late-reversal source and its data stay together in `late_reversals/`. PDF rendering uses pdfLaTeX, PGFPlots 1.18 and pdfcrop. Without TeX, the numerical outputs and editable sources are still generated. The late-reversal and signed-load studies can also render with Matplotlib.

| Calculation | Topic | Numerical outputs under `results/recalculated/` |
|---|---|---|
| Radial decay measure, wall responses and product verification | `radial-measure` | `radial_measure/modal.csv`, `physical_wall.csv`, `product_density.csv` in the same directory |
| Single and parallel U-tubes, grout and ground fields, and redistribution of branch flow | `fixed-flow` | `fixed_flow/comparisons.json`, field and circuit arrays, `fixed_reference/` |
| Conduction and steady eastward flow on the same geometry | `conduction` | `conduction/checks.csv`, return histories and west/east probe temperatures |
| Speed order, moving line source and inherited wall flux | `speed-order` | `speed_order/histories.csv`, `paired.csv`, `split.csv`, `line-source.csv`, `refinement.csv` |
| Groundwater reversal and oblique turn with speed change | `groundwater-turns` | `flow_turns/histories.csv`, `plumes.csv`, `direction-contrasts.csv` |
| Reversals after prolonged heating, including the radial truncation check | `late-reversals` | `late_reversals/late-reversals.pdf`, `contrast.csv`, `matched-lags.csv`, `histories.csv`, `maps.csv`, `truncation.csv` |
| Finite-duration reversal and interval refinement | `gradual-reversal` | `gradual_reversal/errors.csv`, `orders.csv`, `resolution.csv`, `peaks.csv` |
| Reversal in parallel U-tubes with a 35/65 split | `parallel-reversal` | `parallel_reversal/branches.csv`, `errors.csv`, `timings.csv` |
| Moving line source and return temperatures after reversal | `line-source` | `return_comparison/line-{5,20,50,difference}.csv`, `east-controls.csv`, `peaks.csv` |
| History and bearing contributions to return temperature, including equal pipes | `bearing-controls` | `bearings/summary.csv`, `checks.csv`, `reverse.dat`, `turn.dat`, `equal.dat` |
| Reversal timings with field sampling and output | `reversal-timing` | `timing/spectral.csv`, `timing/fe.csv` |
| Injection, recovery and extraction with changing groundwater | `signed-load` | `signed_load/history-errors.csv`, `observations.csv`, `plume-errors.csv` |

### Isolating the effect of earlier heating

Run `python reproduce.py bearing-controls` for a fresh calculation of all three comparisons. Both solvers start from equilibrium and use the same speed schedule for three returns per layout.

- **T** follows eastward flow until dimensionless time 5, then turns.
- **E** keeps the eastward bearing throughout.
- **D** uses the final bearing from the onset of flow.

The return difference T − E equals (T − D) + (D − E). After the turn, T and D experience identical flow, so T − D measures the effect of their different thermal histories. D − E compares the two fixed bearings. The 180° reversal maintains Pe = 1. The 60° turn reduces Pe from 1 to 0.5 in all three histories. A second reversal uses equal pipes aligned with the flow. The spectral calculation expresses the fixed-bearing problem in flow-aligned coordinates. The FE calculation prescribes the bearing on a stationary mesh.

In `plots/turn-histories.pdf`, both wall heat flux comparisons use the profiles at τ = 100. The eastward reference follows the same speed history as the corresponding turn. In this plot and `plots/speed-histories.pdf`, return temperature differences are expressed in kelvin for a heat input of 40 W/m and a ground conductivity of 2.4 W/(m K).

`groundwater-turns` and `all` include the bearing comparisons and reuse common trajectories from the same calculations. For a quick reanalysis, `assess` writes the same comparisons under `results/from-records/`. The optional `reversal-timing` command runs both solvers concurrently with one numerical thread per solver. It checks return, wall flux and ground temperature against the saved reversal. Elapsed times depend on hardware.

### Duration of heating before reversal

For a quick comparison from the stored trajectories, run the following command.

```sh
python reproduce.py late-reversals --replay
```

Open `results/from-records/late_reversals/late-reversals.pdf`. The six panels show the return temperatures, their difference at equal elapsed time since reversal, wall fluxes around the borehole and ground temperatures along the east–west axis. The editable `late-reversals.tex` file and its `data/` directory are saved beside the PDF. The plot uses pdfLaTeX, PGFPlots 1.18 and pdfcrop when available. A Matplotlib rendering is provided for installations without TeX.

To solve from the physical inputs and regenerate the same outputs under `results/recalculated/late_reversals/`, run

```sh
python reproduce.py late-reversals --workers 2
```

This calculation and `all` require a C++17 compiler and LP64 BLAS and LAPACK. The compiler links to Accelerate on macOS. On Debian or Ubuntu the development libraries are `libblas-dev` and `liblapack-dev`. Use `--workers 1` to reduce the memory used by the plume evaluation. The replay needs only the Python dependencies to generate the numerical results and a PDF.

The [single U-tube](studies/single_u/case.py) receives a constant unit heat load. Groundwater is stationary up to dimensionless time 1, then flows east at Pe = 0.25 until time 3 and at Pe = 1 until time 20 or 50. Flow reverses at the same speed and continues to time 100. Each solver starts from equilibrium. The difference is the return for the later reversal minus that for the earlier reversal at equal times **since the change in direction**. At 40 W/m and 2.4 W/(m K), both calculations give a maximum sampled difference of 0.482 K at a lag of 29.5 diffusion times (46.1 h for a 75 mm radius and ground diffusivity of 10⁻⁶ m²/s).

[The wall calculation](studies/late_reversals/wall.py) integrates the inherited temperature against the outgoing radial mode. [The plume calculation](studies/late_reversals/field.py) evaluates the same spectral integral in physical temperature harmonics to reduce cancellation. Both use the multipole solution at reversal. The upper integration radius is chosen from that field, with no imposed exterior boundary there. The 26-radius calculation varies only this limit. The [numerical records](reference/README.md#late-reversals) include both resolutions, the unchanged-velocity control and the independent FE comparisons.

### Reversal over a finite interval

```sh
python reproduce.py gradual-reversal --replay --plots
```

The [signed velocity](studies/gradual_reversal/inputs.py) varies as −tanh[2(τ−5)]/tanh(2) from τ = 4 to 6. The multipole calculation uses the exact mean velocity on each of 2, 4, 8 or 16 equal intervals. FE samples the continuous law at the midpoint of each integration step and recovers wall flux at the observation time. The comparison includes both an abrupt reversal at τ = 5 and continued eastward flow.

With 16 intervals, relative RMS differences from FE over the transition are 0.00468% for the return and 0.214% for wall flux. The local ground difference at τ = 6 is 0.0265%. The successive differences in [orders.csv](reference/gradual_reversal/orders.csv) use the multipole calculations alone. The plot is `plots/gradual.pdf`.

### Parallel U-tubes

```sh
python reproduce.py parallel-reversal --replay --plots
```

The [four-pipe layout](studies/parallel_reversal/common.py) directs 35% of circulation through pipes 1 and 3 and 65% through pipes 2 and 4. The study checks the common supply, unit total load and heat balance of each branch at every observation. At τ = 100 the share of pipe 1 has fallen by 7.17 percentage points and the share of pipe 3 has risen by 6.99 points relative to continued eastward flow. Their combined share decreases by only 0.186 points. The mixed return differs from FE by 0.0161% in relative RMS over the full history. See `plots/parallel.pdf` and [branch histories](reference/parallel_reversal/branches.csv).

### Moving line source

```sh
python reproduce.py line-source --replay --plots
```

[The line-source calculation](studies/late_reversals/line_source.py) integrates the circumferential mean at one borehole radius in a uniform stream. A constant borehole resistance cancels when the same heat load is applied in both histories. Integration uses 128 Gauss nodes per subinterval with checks at 64 nodes and by direct angular averaging. The comparison uses a heat input of 40 W/m and ground conductivity of 2.4 W/(m K).

- `line-5.csv`, `line-20.csv` and `line-50.csv` give the return after reversal minus the return under continued eastward flow. For [reversal at τ* = 5](reference/return_comparison/line-5.csv), the maximum increases are 0.244 K for the multipoles, 0.245 K for FE and 0.705 K for the moving line source. At τ = 100, the multipole and FE solutions both give a decrease of 0.104 K. The circumferentially averaged moving line source with constant borehole resistance misses this change in sign. See `plots/line-comparison.pdf`.
- [The equal-lag comparison](reference/return_comparison/line-difference.csv) subtracts the two reversed histories after heating for 50 and 20 diffusion times. All three methods give 0.482 K at lag 29.5. The two individual line-source discrepancies of about 0.092 K nearly cancel in this difference.

Omit `--replay` from any of these commands for new calculations from the physical inputs. Each command writes to `results/recalculated/` by default. The standalone `line-source` calculation skips the remote plume reconstruction for the two late turns. The `all` command reuses the complete solutions computed in the same run. All comparisons use observations at common times. FE results enter the assessment after the physical calculations.

### Comparing two speed orders

`speed-order` compares low-first and high-first histories at equal net displacement. The independent uniform-stream calculation integrates the moving line-source kernel over emission times from 1 to 5. Earlier and later emissions cancel in the difference. At times 6 and 20, the calculation reports RMS magnitudes and spatial correlations against the FE plume difference in the near window. Refinement uses all 448 common observations, trapezoidal integration in time and the angular mean of squared wall-flux differences.

The common [single-U driver](studies/flow_turns/run.py) advances both speed orders, the reversal, the oblique turn and the fixed pair from startup through dimensionless time 100. At the decrease in Pe from 1 to 0.5, `split.csv` separates heat inherited at the switch from subsequent wall forcing. The calculation holds the coupled wall trace fixed while evaluating both contributions. The inherited flux is compared with FE evolution with a zero wall temperature. The sum is compared with the continuously heated coupled FE solution.

### Numerical references

[Reference records](reference/) contain numerical solver and FE outputs. CSV files hold the reported assessments and NPZ files hold named numeric arrays readable with NumPy. Time histories, angular flux distributions and spatial fields are compared at common observation nodes. The [independent transformed-wall evaluator](verification/laplace/model/boundary.py) is used solely to verify the radial wall response.

## Citation and license

Prieto, C. (2026). A time-domain multipole expansion for ground heat exchangers under changing groundwater velocity. *arXiv*. [https://doi.org/10.48550/arXiv.2612.39099](https://doi.org/10.48550/arXiv.2612.39099)

Please cite the preprint when referring to the method and identify the software version used in your calculations. [CITATION.cff](CITATION.cff) provides the citation details for both.

The [MIT license](LICENSE) applies only to the software and its documentation.
