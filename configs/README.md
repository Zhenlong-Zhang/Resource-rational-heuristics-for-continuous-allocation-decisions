# Configurations

This directory contains source-controlled scientific settings and output schemas.

- `positive_need_spec.json`: frozen finite-support positive-need environment specification
- `solver_heldout_configs.json`: prespecified held-out solver environments
- `strategy_mapping_environments.json`: selected strategy-mapping environments
- `strategy_mapping_output_schemas.json`: required collected-output schemas
- `scarcity_frozen_settings.json`: scarcity thresholds, numerical settings, and
  episode/stream contracts
- `scarcity_output_schemas.json`: ordered schemas for portable scarcity summaries and
  paired metrics

Generated simulation outputs belong under `results/` and are not source-controlled.

## Finite Tutoring Settings

- `optimization_grid.json`: 35 fixed C2/C3 parameter settings, two exact-rational
  engineering bands and three illustrative shared-duration members.

- `perturbed_tutoring_conditions.json`: four fixed C2/C3 prior perturbations
  for a fresh 90-root-per-variant screen, not a holdout or historical output.

- `paper_figures.json`: frozen six-price ordering, four-figure layout and metric
  definitions for the source-to-paper reproduction entry. It is a plotting recipe,
  not a substitute numerical model or a file of accepted results.

- `tutoring_conditions_baseline.json` and `tutoring_conditions.json`: baseline
  and revised finite task; the revised C3 centres are [50, 70] rather than [60, 60].
- `tutoring_design_revision_v02.json`: C3-only change, input/source integrity
  checks and rationale. Public hashes bind the scientific-only configuration.
- `tutoring_identifiability_validation.json`: fixed synthetic response-rule,
  motor-noise, lapse and participant-count assumptions for C2 recovery.
- `tutoring_paired_horizon.json`: 400 paired episodes per active template, fixed
  latent/report seed namespaces and the 20-query comparison cap.
- `tutoring_finite_auxiliary.json`: exact ENGAGEMENT schedule seed, parity/geometry
  counts, complete terminal pooling recipe and numerical-bound display levels.
- `tutoring_terminal_time_v01.json`: ten terminal macros, assumed timing profiles,
  price multipliers and initial/conditional-terminal sensitivity settings.
- `tutoring_cost_aware.json`: frozen repeated selected-macro working-population
  recipe, potential-stream namespace, original decision tolerances and public
  source-generation dependencies. No personal question-time price or query cap.
- `tutoring_cost_aware_selection.json`: explicit example stable coordinates for
  the selected-trial CLI; changing a selection never renumbers or reseeds it.
- `personal_time_reference.json`: separate finite expected-endpoint recipe,
  fixed native source scope and whole-person/equal-schedule aggregation.
- `personal_time_base.json` and `personal_time_instance.json`: explicit request,
  belief-reading, terminal and random-choice operation costs, valuation and
  native random-allocation law. These are reference assumptions, not estimates
  of all human task durations or adoption of a final paper model.
- `personal_time_design.json` and `personal_time_root_identity.json`: native
  source design and exact original scientific root identities. The runner
  regenerates roots; stored identities do not substitute for input generation.
- `personal_time_selection.json`: small original-coordinate selection, distinct
  from the complete 450-endpoint reference.
- `personal_time_sensitivity.json`: six fixed absolute GPA/personal-second
  prices and original stream identities for the repeated-myopic comparison.
  Original request/read and terminal proxies remain fixed; this recipe does
  not calibrate human timing or change the baseline reference.
- `true_need_diagnostics.json`: exact simulated-need tie exclusion, initial-budget
  normalization, two distinct OLS estimands and descriptive fixed-schedule SD.
- `personal_time_diagnostics.json`: allocation/welfare estimands, tie
  tolerances, native denominator, latent law and equal-schedule reduction for
  checked outputs of `personal_time_sensitivity.json`.
- `tutoring_optimality_v01.json`: numerical-envelope tolerances, full affordable
  horizon and computational refinement limits. A depth limit bounds refinement,
  not the number of legal information-acquisition actions.

## Statistical Settings

- `conditional_statistics_environment.json`: exact Python, R, R-package and
  Node reference versions for the conditional mixed-model, paired-coverage,
  direct-fit-power and comparison workflows. The same scientific pins are
  packaged with `src/tutoring_statistics/data/`; both must remain consistent.

- `native_design.json`: resolved synthetic budget-only source design used by
  the native calibration; not a human-session or cap20 validation claim.
- `within_statistics.json`: fixed coverage/midpoint rosters, original small
  selections and reference Python version. Full execution defaults off; the
  notebook does not change seeds or input laws when selecting a smaller check.
- `native_calibration.json`: exact 40-subcase roster, seeds, laws, 250-attempt
  batches and 10,000 attempts per subcase (400,000 total). Smoke selects fixed
  batches without changing RNG shapes or truth definitions.
- `native_reference_environment.yml`: Linux x86-64 reference numerical builds.
  Exact native projection bits depend on the numerical environment, not only seeds.
- `native_reference_constraints.txt`: preserve reference NumPy/SciPy versions
  and compatible plotting/table dependencies when installing the native-state
  notebook or the supplementary paired Gamma diagnostic. The paired reference
  is also Python3.10.9/NumPy1.23.5/SciPy1.10.0, distinct from the earlier
  historical calibration environment.

- `expected_gpa_analysis.json`: nine prespecified budget-only nominal tests,
  one nonprimary diagnostic, fixed arm weights, tails, support and eligibility
  rules. This is not the historical multiplicity policy or a calibration output.
- `h6_h7_surplus.json`: prospective C2/C3 surplus-primary, expected-GPA-secondary
  role mapping. It references unchanged nominal results and forbids secondary
  rescue; it does not modify their original identities or claim human validation.
- `h6_h7_algebra_fixture.json`: original deterministic 25-person/250-row API
  fixture recipe, including exact projection arithmetic. Its prescribed targets
  are algebra-test inputs, not native-task histories or simulated human choices.

- `tutoring_calibration_v01.json`: 30 cells, fixed seeds, historical error
  policies and 390,000 simulation attempts.
- `tutoring_bounded_robustness_v01.json`: ten bounded-generator cells; six
  supported means and three unavailable slopes remain in nine test slots.
- `tutoring_identifiability_robustness_v01.json`: 30-state C1 audit, deterministic
  projection schedules and twelve variance-adaptive calibration cells.
- `tutoring_power_sensitivity_v01.json`: 28 conditional moment/power scenarios,
  not a final recruitment recommendation.

- `strategy_cards.json`: original 450-root, six-policy budget-only comparison,
  one fixed adaptive replicate per root, exact stream identity and separate
  Python/NumPy/Node numerical scope. `personal_time_reference.json` provides
  the native input recipe, not the decision policy. See the
  [strategy-card notebook](../notebooks/finite_tutoring/strategy_card_comparison.ipynb).
- `operation_menu.json`: two evaluated roots, seven fixed procedures and eight
  exact prices for saved pair/menu and sufficient symbolic cost conditions.
- `operation_costs.json`: the original five variant-0/main-1 roots, eight exact
  binary64 prices, literal three-price subset and four fixed ask-once directions.
  Unknown operation times remain symbolic, with a separate one-second member.
## Standalone Preview

`tutoring_preview.json` pins `tutoring_conditions.json` and supplies the
accepted browser display/feedback settings. Its fixed profile resolves four
practice and ten main tasks with budget-only questioning. It is separate from
formal study deployment and from policy-analysis configuration.
