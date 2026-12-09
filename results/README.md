# Reference results and reproduction

These are the published reference values. New runs write under `outputs/` by default. Commands below assume an activated project environment in the repository root. The [report](../docs/Report.pdf) includes a reproducibility appendix that uses the original research filenames; the commands here are their release equivalents.

## Main planar model

| Case | Separated density, mean $W_1$ | Forecast, mean $W_1$ | Kernel, relative $L^2$ |
|---|---:|---:|---:|
| [Two-type pursuit](2d/p2_pursuit/metrics.json) | 0.040 | 0.097 | 2.01% |
| [Three-type rotor](2d/p3_rotor/metrics.json) | 0.095 | 0.134 | 6.84% |
| [Four-type chase](2d/p4_chase/metrics.json) | 0.132 | 0.157 | 7.95% |
| [Four-type counterrotation](2d/p4_counterrotation/metrics.json) | 0.115 | 0.164 | 4.83% |

Density scores are type-mass-weighted periodic Wasserstein-1 distances in radians, averaged over three held-out paths and eight time windows. The relative kernel error compares a single fitted force field with its generating law over the periodic displacement domain. Each case has one `metrics.json` and one `observations.npz`. The NPZ stores fitting designs and responses, separated and labeled held-out block moments, and initialization information. It supports refitting and scoring. Use simulation mode to regenerate the high-frequency observations.

~~~bash
python examples/moving_types_2d.py
python examples/moving_types_2d.py --stage evaluate --cases p3_rotor --gif
python examples/moving_types_2d.py --stage simulate --cases p4_chase
python examples/plot_rotor.py
~~~

The first command refits the saved equations. The second uses the saved data and runs new forward trajectories, with the benchmark's independent forecast seeds. The third rebuilds one full case from particles. The last regenerates the three figures in the revised paper under `outputs/figures/`. See the [rotor movie](2d/p3_rotor/p3_rotor.gif) and the [window-by-window walkthrough](2d/p3_rotor/time_windows.gif).

## Mixed-start rotor

The mixed experiment uses the same pooled initial positions, fractions, tensors, and force laws as the original rotor. A balanced random reassignment of type labels leaves the initial pooled observation unchanged. Each arm fits a single law across eight fitting paths and evaluates separation on three independent held-out paths.

| Quantity | Original starts | Mixed starts |
|---|---:|---:|
| Mean pairwise overlap of initial conditional densities | 0.179 | 0.951 |
| Separated density, mean $W_1$ | 0.095 | 0.079 |
| Common-profile baseline, mean $W_1$ | 0.641 | 0.100 |
| Relative interaction-kernel error | 6.84% | 53.74% |

The baseline gives each type its known fraction of the observed total at every location. Under mixed starts, the separation beats this baseline by 0.021 radians on average. The source-averaged interactions have 7.22% error although the individual pairwise kernels are harder to recover. [Full scores and fitted coefficients](2d/mixed_rotor/metrics.json) · [Initial density comparison in the report](../docs/Report.pdf#page=8)

~~~bash
python examples/mixed_rotor.py --workers 2
~~~

This reruns all eleven mixed paths, compares them with the saved original rotor, and writes `outputs/mixed_rotor/metrics.json`.

## One and three dimensions

- **1D.** The original two-type model uses two scalar diffusivities. Compare the [scale-one reference](1d/scale_1/metrics.json) with the [scale-five fit](1d/scale_5/metrics.json), [coefficients](1d/scale_5/kernel_coefficients.csv), and [kernel figure](1d/scale_5/interaction_kernel_comparison.png).
- **3D.** The [comparison table](3d/comparison.csv) and eight case-level metrics files cover three, five, six, and seven types with common or varying force shapes. Here the **density** metric is relative spatial $L^2$, not the planar transport distance. The saved first held-out seven-type path supports the [3D visualization](3d/seven_type_recovery_3d.gif). The simulation command regenerates the full path archives for the selected model.

~~~bash
python examples/two_types_1d.py --kernel-scale 5 --plots
python examples/directional_types_3d.py
python examples/directional_types_3d.py --gif
python examples/directional_types_3d.py --simulate --populations 3 --cases shared_shape
python examples/directional_types_3d.py --simulate --full
~~~

The default 3D command renders the archived comparisons. The final command runs all eight physical cases.

## Supporting results

The [supporting studies](supporting_studies/) contain compact historical tables for the scalar higher-mixture estimator, temporal reconstruction, two frequency cutoffs, richer planar force families, and a forecast control using the true initial cloud or true kernel. See Appendix B for those experiments' definitions and budgets. Their exploratory drivers belong to the research archive. Two CSVs omit a workstation-specific file-path column; numerical columns are preserved.

## Development checks

From the repository root, run `python -m unittest discover -s tests -v`. The small suite exercises mathematical identities and regression behavior. The example commands above handle numerical reproduction separately.
