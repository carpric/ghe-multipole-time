# Numerical records

The NPZ archives are numeric arrays readable with `numpy.load(path, allow_pickle=False)`. The records contain physical observables sampled in dimensionless time. For the directional trajectories, `t` and `ret` give the return history, `flux` holds the wall samples in increasing geographic angle and `plume` holds the field at the times in `snap`. Probe windows and their ordering are defined in [the geographic case specification](../studies/directional_reference/design.py).

In `bearings/`, each solver archive stores the observation times `t` and three normalized return temperatures. The keys `turn`, `east` and `fixed` denote the changed bearing, the eastward bearing and the final bearing applied from flow onset. The spectral archives include angular orders, transfer errors and overlap-edge temperatures. The FE records include the node counts. In the flow-turn tables, the columns ending in `_coarse_to_fine` compare the coarse and fine grids. The columns ending in `_refinement` compare the fine and extra grids.

`summary.csv` reports contributions at the time of the **total** peak. Empty crossing fields mean the total did not change from positive to nonpositive after the peak. `checks.csv` includes maximum post-turn discrepancies. The histories under `bearings/` use normalized temperatures. The plotting files `plot_data/return-*` and the difference columns in `plot_data/speed-return-*` and `plot_data/turn-return-*` use kelvin, with a temperature scale of (40 W/m) / (2.4 W/(m K)). The individual returns remain dimensionless.

The angular wall fluxes in `plot_data/turn-wall-*` are sampled at τ = 100. The columns `east1` and `reverse` compare eastward and reversed flow at Pe = 1. The columns `east` and `ob` compare eastward flow and the 60° turn at Pe = 0.5. The angle is measured counterclockwise from east.

The `model-*.npz` records in `conduction/` and `speed_order/` are full spectral calculations. The accompanying `fe-*.npz` files are independent FE runs. The comparison routines read the stored temperatures after the calculations. [diagnostics.csv](diagnostics.csv) records each interval's angular order, the maximum error in restoring physical temperature at a switch, the largest temperature magnitude at the overlap edge, and the largest circuit and interface residuals. A zero edge entry for a constant velocity indicates that no transfer was required.

[conduction/checks.csv](conduction/checks.csv) gives time-weighted return and angular flux errors for sustained conduction and Pe = 0.5. It also reports the return and ground temperatures six radii west and east of the center at dimensionless times 1, 10 and 100. Each refinement difference is normalized by the finer result of that method.

In `speed_order/`, [paired.csv](speed_order/paired.csv) gives the relative difference between the two speed orders at times 5, 6, 20 and 100. Each method uses its own paired RMS signal as denominator. Empty cells indicate a paired FE signal below 10⁻⁶. The full observation series in `contrasts.csv` includes the signed return difference, the RMS flux and field differences, the FE signal and the contrast resolution test.

[split.csv](speed_order/split.csv) uses the `inherited`, `driven` and `total` angular flux arrays at four lags following the final speed change. The total is evaluated independently on the grout side. At each lag the contributions must sum to this flux within 2 × 10⁻¹¹ in absolute normalized units. The homogeneous-wall comparison uses `transfer-fe-*.npz` and the total uses the coupled FE history.

In `speed_order/`, `line-source.csv` compares the two plume differences with 32 and 64 quadrature points per interval. `refinement.csv` reports the change from fine to extra resolution relative to the extra-resolution norm.

The signed-load records retain the continuous contribution `fluid_base` and the two algebraic `offsets`. At a load jump, add the relevant one-sided signed load times each offset to the common base. This recovers both fluid temperatures without interpolating across the jump. The CSV assessments give absolute discrepancies and relative errors where the reference signal is resolved.

The FE archives come from independent, boundary-fitted triangular discretizations. The coarse, fine and extra designations specify numerical resolution. The single-U, parallel-U and radial verification cases have their own refinement definitions in their study scripts. To regenerate the records in a separate output tree, use the study commands in the main README.

## Late reversals

The [two late-reversal histories](late_reversals/) use the same unequal single U-tube at two resolutions, `fine` and `extra`. Files named `model-<resolution>-<turn>.npz` contain the complete spectral solution, including the inherited temperature after reversal. Files named `fe-<resolution>-<turn>.npz` contain the independent FE solution. The clocks differ near reversal. The assessment uses 493 common observations and 96 geographic wall angles. It integrates squared differences by trapezoidal quadrature and normalizes each RMS difference by the finer FE signal. Snapshot percentages are omitted when the reference RMS is below 10⁻⁶.

- [Return contrast](late_reversals/contrast.csv) and [matched lags](late_reversals/matched-lags.csv) give differences in kelvin. The columns `dT` and `fe` use the `extra` grid. The columns `modelFine` and `feFine` use the `fine` grid. [Peak times](late_reversals/events.csv) and [observations](late_reversals/observations.csv) use dimensionless temperatures and absolute dimensionless times.
- [History errors](late_reversals/histories.csv) cover the full history, the first diffusion time after reversal and the entire post-reversal interval. [Field snapshots](late_reversals/maps.csv), [time-integrated field comparisons](late_reversals/spacetime.csv) and [geographic samples](late_reversals/geographic-checks.csv) use fixed east and west axes. The reverse plume lies west of the borehole.
- [Radial limits](late_reversals/transfer.csv) and [truncation](late_reversals/truncation.csv) compare the inherited wall integral cut at 26 radii with the longer limits. The maximum stored temperature over angle sets the extent. The column `log_amplification_at_height_1p8` gives the log amplification for a fixed contour height of 1.8. The column `max_log_amplification` uses the height in `contour_height`. The two tolerances of 10⁻⁸ and 10⁻¹¹ give 52 and 60 radii at the earlier reversal, then 100 and 112 at the later reversal. The off-wall calculation starts the asymptotic decaying branch at 165 and 192 radii, with an additional check at 215.
- [Transfer checks](late_reversals/controls.csv) use the saved pointwise differences in `control-20.npz` and `control-50.npz`. In these two files only, `ret`, `flux` and `plume` store the change caused by restarting without changing velocity. The keys `short_ret` and `short_flux` store the 26-radius control. The `east` array is the uninterrupted return. At time 5, `direct_angular_projection` compares the spectral transfer with direct angular projection. The three differences are stored in `overlap.npz`. The `remote` array gives the additional field check at time 50.

The `--replay` option calculates the tables and plots from the stored arrays. Without this option, the solvers first compute the temperature and flux histories from the specified loads and velocities.

## Gradual reversal

In [gradual_reversal/](gradual_reversal/), `ramp-<intervals>-<resolution>.npz` gives the spectral solution. Both `fe-<resolution>-ramp.npz` files use the continuous velocity profile. Each FE solution serves all four interval counts. The abrupt control uses `flow_turns/reverse-extra.npz`, and the uninterrupted control uses `flow_turns/east-uninterrupted-extra.npz`. The corresponding FE histories are in `directional_reference/`.

[Errors](gradual_reversal/errors.csv) are percentages. Equal start and end times denote spatial snapshots. [Resolution](gradual_reversal/resolution.csv) reports spectral projection, overlap and heat-balance diagnostics. In [orders](gradual_reversal/orders.csv), d2, d4 and d8 compare each discretization with twice as many intervals. Columns p2 and p4 give base-two logarithms of consecutive difference ratios.

## Parallel reversal

The [parallel histories](parallel_reversal/) contain four pipe temperatures `F`, heat fractions `Q`, angular wall flux `flux` and ground snapshots `field`. Each method solves a reversal and continued eastward flow on two grids. In [branches.csv](parallel_reversal/branches.csv), RA and RB are dimensionless returns, mixed is their circulation-weighted average, and QA is Q1 + Q3. Columns beginning with `change_` subtract the continued-flow result. Multiply changes in Q by 100 for percentage points. [Errors](parallel_reversal/errors.csv) include refinement differences for both methods. The generated `timings.csv` reports elapsed seconds for the selected trajectories. A replay reports the archived durations. A fresh run measures local execution times.

## Line-source comparison

The [comparison tables](return_comparison/) contain temperature differences in kelvin. Lag zero is the change in groundwater direction. The calculation uses the single-U reversal and eastward controls at time 5, plus the late-reversal histories at 20 and 50. [Eastward controls](return_comparison/east-controls.csv) pair each late reversal with continuous flow on that solver’s clock. [Matched lags](return_comparison/line-difference.csv) compare the two reversed histories directly. The moving line source is integrated anew in both calculation and replay modes.

The reversal studies recompute these comparisons from the trajectories before checking them against the reference CSV files. At time 5 the calculation uses full-precision return temperatures. Rounding the plotting coordinates in the reference table can affect the last digits of the comparison.
