# Command-Line Workflows

Run commands from the repository root after [installation](../README.md#installation).
For an interactive route with settings and output readers, use the
[thematic notebook index](../notebooks/README.md). Scientific inputs are listed
in [configs](../configs/README.md); generated outputs belong under `results/`.

## Operation Costs

Use Python 3.11.5, NumPy 1.24.3 and Node 22.14.0. The
[notebook](../notebooks/finite_tutoring/operation_costs.ipynb) installs the
matching packages and leaves computation disabled.

```bash
python scripts/reproduce_operation_costs.py all \
  --output results/operation_costs_small --conditions C5 \
  --families noask,ask_once --directions A --workers 1
python scripts/reproduce_operation_costs.py all \
  --output results/operation_costs --workers 4
```

The second command is the complete five-root operation-cost calculation,
not a parameter sweep. Separate `prepare`, `produce`, `check` and `tables`
phases use the same arguments. Repeating a command resumes immutable compatible
checkpoints. `tables` only reduces checked products. Output includes complete
JSON evidence and noask, menu-winner, literal, ask-once and contrast CSVs.
Literal after-search values are conditional; ask-once values are ex-ante.
Unknown coefficients stay symbolic beside an illustrative one-second member.

### Seven-Procedure Menu

After the complete source command above, reduce the two evaluated roots:

```bash
python scripts/reproduce_operation_menu.py all \
  --input results/operation_costs --output results/operation_menu
python scripts/reproduce_operation_menu.py check \
  --input results/operation_costs --output results/operation_menu
```

This saved-only step compares all 42 pairs at eight exact prices, with 16 menu
best sets and sufficient open price/time regions. It preserves symbolic
nonnegative operation durations separately from the one-second member.
Unresolved interval overlap is not a tie; a tie requires a structural or exact
point proof. Extra personal seconds are assigned to the explicitly named policy
without changing tutoring time, information, or outcomes. These comparisons
are not a free online selector or a globally optimal policy.

For this result family alone, the upstream source command may use
`--conditions C3,C5 --families noask,ask_once --directions A,B`. Missing upstream
products cause an error rather than implicit regeneration. Optional `export`
writes `operands.json` from checked products. To recheck these saved mathematical
operands, use `all` or `check` with `--input-kind saved-operands`; this verifies
the interval algebra and saved input bindings, not historical policy execution.
The default checked-products route additionally requires original compatible
source/checkpoint/independent-reader bindings.

## High-Price Population Projection

First generate and independently check the full policy source with
`reproduce_paper_figures.py produce --full` and `check --full`, as shown in
the [notebook](../notebooks/finite_tutoring/high_price_population.ipynb).
Use Python 3.10, NumPy 1.23.5 and Node.js 22.14.0. The policy directory must
remain writable for independent checks. Full public regeneration of every
historical input has not been established; a fingerprint mismatch fails closed.
Then call `reproduce_high_price_population.py --policy-directory PATH --output FILE`.
The fixed-action C2/C4 projection uses exact 53-bit strict-CDF masses, mixing
ten root laws before conditioning on non-ties. It requires all nine schedules
per condition and preserves unavailable ranks. Fingerprints check that regenerated
CDFs and fixed decisions match the intended numerical member; incompatible
binary64 environments fail rather than silently substituting an ideal law.
It does not reconstruct historical observed events or estimate the ten-point
OLS or schedule SD.

`reproduce_high_price_covariance.py --policy-directory PATH --output FILE`
adds the C4 within-root/between-root covariance and variance decomposition.
The loader requires both C2 and C4 source inputs. The nine schedule-specific
values are averaged equally, not pooled across 90 roots. The result describes
the fixed model, not human behavior or causality; full historical upstream
regeneration has not been verified.

`reproduce_high_price_zero.py --policy-directory PATH --output FILE` separately
checks C1/C3 when all fresh high-price policies stop without asking at index 500.
It requires positive gap variance in every schedule and verifies the zero
population slope with independent finite-53-bit calculations. The full public
policy source is required; the result is a fresh conditional calculation, not
the historical source-bound witness certificate or ten-point OLS.

## High-Price Repeated OLS

`reproduce_high_price_ols.py --replicates 2:1840 --output results/high_ols.json`
regenerates fixed-law latent needs and analyzes nine ten-root OLS fits per
repetition. It does not run policies. A regenerated dataset is not authenticated
as the historical dataset merely because its seed and configuration match.
Use `--endpoints FILE --endpoints-sha256 SHA256` instead to analyze a supplied
ordered JSON array of endpoint records. Each record contains `replicateId`,
`rootKey`, `ordinal` and an `endpoint` with matching `rootKey`, `initialBudget`,
`remainingBudget`, `queryCount`, `latentLogical`, `latentDisplayed`, `nonTie`,
`status`, `reason` and `higherNeedShare`. Order is repetition, schedule, main
root; missing or duplicate coordinates are rejected. The caller must separately
establish the data's origin and independent reception; the hash checks bytes
only. Original endpoints are not distributed in this repository.

Both inputs produce exact fits and empirical CDFs. The complete fixed-sample
vertical CDF bound is conditional on the stated iid and non-adaptive selection
assumptions and is not a slope interval. See the [notebook](../notebooks/finite_tutoring/high_price_ols.ipynb).

`reproduce_high_price_variance.py --fits FILE --fits-sha256 SHA256 --output FILE`
decomposes the saved nine-schedule fit vectors without sampling or refitting.
The default expects repetitions 2:1840; use `--replicates` for a smaller
contiguous roster. Input SHA-256 binds bytes, not their scientific origin.
Deterministic outward arithmetic bounds are not confidence intervals, and the
iid components require the stated conditional assumptions. Fresh fixed-seed
fits are not automatically the accepted historical fits.

## Saved-Design Precision Planning

`reproduce_canonical_laws.py --output results/canonical_laws` checks the fixed
90-root, two-recipient 53-bit latent input and generates three complete
no-draw report tables. An optional `--historical-tables` compares scientific
payloads only; it does not copy historical execution identities. Fresh table
bytes are also compared to three accepted product fingerprints without any
historical files; unmatched outputs are labeled new and unverified. Bits may
differ across numerical environments, and matching payloads do not
prove general CPU, BLAS, IFUNC or historical-policy equivalence. The fixed
latent law is an adopted scientific input, not a fresh exp/log reconstruction.

The bounded-prefix extension consumes the same complete checked preparation
directory (or explicit saved-design operands via `--input-kind saved-designs`):

```bash
python scripts/reproduce_bounded_prefix.py --input results/coefficient_c5_full --output results/c5_bounded_prefix.json
```

The saved-operands route certifies only its supplied geometry, not a historical
execution or finite law. For the accepted C5 geometry the conservative
single-look family count is 1840, including one arbitrary bounded historical
replicate and 1839 future repetitions. This is conditional design planning,
not executed sampling or achieved precision. It assumes bounded shares and
independent future root-by-replicate outcomes under a fixed numerical policy;
the historical same-policy 268 certificate is a different rule.

The separate planning entry reads a complete checked C5 preparation:

```bash
python scripts/reproduce_precision_planning.py all \
  --input results/coefficient_c5_full --output results/c5_precision_plan
python scripts/reproduce_precision_planning.py check \
  --input results/coefficient_c5_full --output results/c5_precision_plan
```

Generate those inputs with the `c5 --full` route below if needed. The planning
entry does not implicitly generate missing inputs. `plan.json`,
`independent_check.json` and `precision_counts.csv` preserve six n/n-1
certificates. The old EB five-look floor is necessary only; new centered
Hoeffding/Bernstein bounds are conditional sufficient single-look plans.
For supplied mathematical inputs use `--input-kind saved-designs --input
operands.json`, created by `c5_precision_reproduction.operand_document` from
nine saved design payloads and their summary. That mode verifies the conditional
math, not finite-law or historical execution. No policy sampling, matrix
inversion, achieved precision or adoption of a new confidence rule is implied.
The retained non-adoption field refers to the historical planning certificate,
not to subsequent project decisions or independently authorized campaigns.

## Coefficient Diagnostics

Use the original Python 3.10 / NumPy 1.23.5 environment, not the operation-cost
environment. A complete compatible sealed paper bundle can be diagnosed
without running policies:

```bash
python scripts/reproduce_coefficient_diagnostics.py diagnose \
  --input results/paper_figures/paper --output results/coefficient_diagnostics
python scripts/reproduce_coefficient_diagnostics.py check-diagnostics \
  --input results/paper_figures/paper --output results/coefficient_diagnostics
python scripts/reproduce_coefficient_diagnostics.py c5 \
  --only C5:0:1 --output results/c5_preparation_small
```

For a complete original C5 deterministic preparation, replace `--only C5:0:1`
with `--full`; `--policy-input` can reuse a compatible checked six-price source.
The `fresh --full` mode explicitly regenerates the expensive original endpoints
before diagnosis. No new Monte Carlo replicate or policy-estimation plan is
part of C5 preparation. See the
[notebook](../notebooks/finite_tutoring/coefficient_precision.ipynb) for exact
scientific boundaries and saved-versus-fresh options.

For the supplemental fixed-population projection, use
[c5_projection.ipynb](../notebooks/finite_tutoring/c5_projection.ipynb).
`prepare_c5_projection_inputs.py` constructs its source inputs and can optionally
accept already-generated canonical report products via `--report-dir`; both paths
check their adopted byte identities. `reproduce_c5_projection.py` exposes
sampling, replay, conditional reduction and redraw. Historical first-repetition
data must be supplied separately; new outputs do not establish historical or
cross-runtime bitwise equivalence.

The separate `fresh_c5_run.py` route can prepare an independently named first
repetition without the historical prefix. Its full-roster implementation remains
under validation; its audit is descriptive, not a confidence or historical
equivalence certificate. See the notebook for staged input and output paths.

For the original compact dataset, use `import-original` rather than the
paper-bundle reader. Supply `admitted_rows.json`, `public_summary.json` and
`true_need_schedules.csv` in one directory. The importer checks exact scientific
content hashes, the complete row roster and saved-coefficient linkage; it does
not construct a policy epoch or replace the original provenance flags.

```bash
python scripts/reproduce_coefficient_diagnostics.py import-original \
  --input results/original_coefficient_inputs --output results/original_import
python scripts/reproduce_coefficient_diagnostics.py diagnose-original \
  --input results/original_import --output results/original_diagnosis
python scripts/reproduce_coefficient_diagnostics.py check-original \
  --input results/original_import --output results/original_diagnosis
```

This optional reuse mode evaluates saved scientific inputs without policy runs
or refitting. `fresh --full` remains independent of those files. The import is
not itself a revalidation of historical execution or whole-population parity.

## Paper Figures

With Python 3.10, NumPy 1.23.5 and Node 22.14.0, one command regenerates native
inputs, all six prices x 450 roots, independently checks each policy record,
reduces matched true-state outcomes and draws all four paper figures:

```bash
python scripts/reproduce_paper_figures.py all --full --output results/paper_figures --workers 1
```

Set `--workers` to available CPUs for independent root processes. Repeating this
command resumes missing producer and independent-check records. It does not
replay completed matching policies. Sources, numerical build, selection and
recipe must match; otherwise use a new output directory. Numerical threads
should be set to one per process to avoid oversubscription.

For a small real entry check, replace `--full` with `--only C1:0:1`. Partial runs
produce diagnostic records but no full paper figures. If matching public
six-price checked outputs already exist, reduce them without simulating policies:

```bash
python scripts/reproduce_paper_figures.py reduce --full --input results/personal_time_sensitivity --output results/paper_from_checked
python scripts/reproduce_paper_figures.py redraw --input results/paper_figures/paper --output results/paper_redraw
```

`redraw` requires `figure_bundle.json` and its checked reductions from a complete
prior `all` or `reduce` run, not arbitrary CSVs. The four files are
`figure_1_framework.png`, `figure_2_allocation_distances.png`,
`figure_3_utility_and_search.png` and `figure_4_true_need_coefficients.png`,
under `paper/figures/` for `all`/`reduce`, or the requested redraw output.
Each PNG has a vector-PDF counterpart. The framework compares .001 and .01
combined GPA per personal second. The source-calling reduction also writes
`paper/actions/action_conditions.csv` and `trial_actions.json`: actual routines, paid questions
by displayed slot and logical A/B recipient, and explicit endpoint denominators.
Allocation-distance stars do not identify the routine that was executed.
The frozen plot definitions are in `configs/paper_figures.json`. Expected-only
stops receive target-key fixed model outcomes, not invented historical search
trajectories. SD bars describe nine fixed schedules, not population uncertainty.
The notebook [paper_figures.ipynb](../notebooks/finite_tutoring/paper_figures.ipynb)
provides installation, configurable calls and figure display.

For staged execution, `produce` uses the same selection/output as `all` but
stops after producer records. `check --input OUTPUT/policy --output CHECK_OUTPUT`
uses the same selection, validates producers and resumes missing independent
records; it refuses missing producers. Follow with `reduce`. Numerical kernels
are shared with `all`, not reimplemented. Source-bound old records remain usable
when their numerical identity matches; changed rendering requires a new
reduction destination and does not authorize editing old seals.

Optional `redraw-original --input ORIGINAL_SUMMARIES --output NEW_FIGURES`
authenticates exact `saved_summary.json` and `public_summary.json` scientific
bytes. It produces an explicitly historical redraw, not a fresh independently
checked epoch or an actual-action/question table. Arbitrary summary files are
refused. Fresh reproduction has no dependency on these optional external data.

## Fixed-Design Strategy Cards

`reproduce_strategy_cards.py` runs the original 450-root six-policy comparison
without private input archives. Use Python 3.11.5, NumPy 1.24.3 and Node 22.14.0
in a separate environment. The runner sets numerical threads to one. See the
[notebook](../notebooks/finite_tutoring/strategy_card_comparison.ipynb) for installation.

```bash
python scripts/reproduce_strategy_cards.py prepare --full --output results/strategy_cards
python scripts/reproduce_strategy_cards.py produce --full --output results/strategy_cards
python scripts/reproduce_strategy_cards.py check --full --output results/strategy_cards
python scripts/reproduce_strategy_cards.py aggregate --full --output results/strategy_cards
```

After preparing the roots, the distinct fixed-A ask-once/lower and fixed-two
certified-G partial calculations can be run separately:

```bash
python scripts/reproduce_ask_lower.py produce --inputs results/strategy_cards --output results/ask_lower
python scripts/reproduce_ask_lower.py check --inputs results/strategy_cards --output results/ask_lower
python scripts/reproduce_ask_each_g.py produce --inputs results/strategy_cards --output results/ask_each_g
python scripts/reproduce_ask_each_g.py check --inputs results/strategy_cards --output results/ask_each_g
```

Both accept `--only C3:0:1` to select a prepared root, write separate per-root
outputs, and reject changed input or runtime bindings. The fixed-two output
retains unresolved probability and incurred controller costs: it is not a
complete Q expectation or a claim of historical numerical identity. Its time
coefficients are assumptions, not measured human durations.
These two runners have no per-root locks; concurrent calls must select disjoint
roots to avoid duplicate work.

`reproduce_adaptive_initial.py` provides a separate fresh initial-state
check for prepared C1/C2/C4 roots. It runs no latent or report draws and checks
source-binary64 decisions independently. The full aggregate needs all 270
eligible roots and keeps asking, ties and numerical disagreements unresolved.
The specified A time is a partial-event model, not full personal cost. This
route does not reconstruct historical source64 records or C3/C5 multi-step
certificates. As with the two runners above, concurrent selections must be
disjoint.

`reproduce_six_card_menu.py` combines E/G/H/L/Q and fixed-A ask-once/lower.
Its `produce` and `check` phases accept the same `--inputs`, `--output`, and
optional `--only` arguments. The `aggregate` phase requires the full 450-root
roster and by default freshly rechecks every root; unresolved G or Q states prevent a
ranking. Cost comparisons use the illustrative one-second unknown-operation
member, and additional N costs are unmodeled. These new calculations do not
claim bytewise identity with historical results.

An explicit `aggregate --reuse-checked` option instead reuses content-bound
root checks from a trusted output directory, without rerunning or authenticating
the individual readers. It writes a separate `menu.trusted-checks.json` binding
the check set and menu. Never treat checks from an untrusted source as verified.

`reduce_seven_member_evidence.py` provides a separate conditional reduction of
externally supplied scientific evidence, addressed by its SHA-256:

```bash
python scripts/reduce_seven_member_evidence.py --input path/to/evidence.json --sha256 EXPECTED_SHA256 --output results/seven_member_conditional.json
```

The required input is not distributed here and no public download is currently
provided. This route checks arithmetic and input structure conditional on the
supplied assertions; it does not authenticate upstream evidence, reconstruct
historical trajectories, or re-prove the C3/C5 continuous-outcome bounds. For
C3/C5 it uses only the supplied E-minus-A and N-minus-A bounds; other A
comparisons remain unknown. Its stipulated operation costs are not human timings.

`--config configs/strategy_cards.json` is the default frozen recipe; `--node`
selects the native display runtime. Replace `--full` with `--only C3:0:1,C5:0:1`
for a small selection. Partial aggregation omits `--full`; it retains original
1/90 condition weights rather than renormalizing observed roots. No implicit
production is allowed. Fresh `produce` runs the policy; `check` replays saved
outputs independently; aggregation does neither.

Prepare once before launching separate processes with disjoint `--only`
selections. Per-root locks prevent duplicate writers. Completed outputs can be
reused only with matching source, inputs and numerical build. After an interrupted
process, retain its evidence and remove its lock only after confirming that no
writer remains; do not overwrite partial scientific output.

Outputs are `original_inputs/`, bound `roots.json`/`run.json`, per-root
`producer/` and `independent/` records, then `summary/full/summary.json`,
`condition_cards.csv` and `source_check.json`. Partial summaries have separate
names. The full 30-cell table distinguishes expected five-card points/support
from adaptive numerical enclosures. Its single adaptive replicate per root
does not supply report-stream precision, certified rankings or human targets.

## Complete Cost-Aware Study

`reproduce_cost_aware_study.py` wraps the selected-trial numerical producer and
independent checker in a complete source-to-aggregate workflow:

```bash
python scripts/reproduce_cost_aware_study.py prepare --mode full --output results/cost_study/prepared
python scripts/reproduce_cost_aware_study.py run --prepared results/cost_study/prepared --output results/cost_study/computed --all --workers 1
python scripts/reproduce_cost_aware_study.py aggregate --prepared results/cost_study/prepared --output results/cost_study/computed --summary results/cost_study/summary.json
```

Use `--mode smoke` for one ten-main person, never a full-study claim.
`--people-per-shard` defaults to8 and changes ownership, not RNG keys. `--ids`
selects comma-separated stable shard ordinals instead of `--all`. Completed
shards are source/runtime/input-bound and verified before reuse. Resume reuses
completed trial files, a finished producer or a finished independent checker;
an incomplete trial file must be preserved separately before retrying that
trial. Existing completed computations are not overwritten. Use a new summary
filename when collecting later shards. Numerical-source/runtime changes need a
separate compatible study, not a silent mixture under the same output directory.

Full output has90 performance and2088 estimand rows across18 scenarios,
including36 deterministic initial-asking contrasts and2052 non-Q/supporting
route rows. Exact identity membership and all518400 histories are required.
Performance first averages ten trials/person and then preserves nine variant
strata. Initial/terminal slopes, expected-GPA/surplus resemblance, lower-need
share and sensitivity endpoints retain their original definitions. Missing
computation, unsupported endpoints and scientific ineligibility stay distinct.
The standardized-variant diagnostic has no MCSE; the assigned-person route uses
its original ratio-estimator MCSE. Candidate H6/H7 and negative directions are
retained, without human inference or a continuous rate boundary.

## Selected Cost-Aware Trials

Use the [cost-aware notebook](../notebooks/finite_tutoring/cost_aware_computation.ipynb)
or the following portable stages. Each output directory must be new.

```bash
python scripts/reproduce_cost_aware_tutoring.py prepare --config configs/tutoring_cost_aware.json --selection configs/tutoring_cost_aware_selection.json --output results/cost_aware/inputs --node node
python scripts/reproduce_cost_aware_tutoring.py produce --config configs/tutoring_cost_aware.json --selection configs/tutoring_cost_aware_selection.json --inputs results/cost_aware/inputs --output results/cost_aware/records
python scripts/reproduce_cost_aware_tutoring.py check --config configs/tutoring_cost_aware.json --selection configs/tutoring_cost_aware_selection.json --inputs results/cost_aware/inputs --records results/cost_aware/records --output results/cost_aware/checked --node node
```

`--selection` is a JSON array of objects with exactly `conditionId`,
`scheduleVariant`, `mainIndex`, `replicateId` and `scenarioId`. Coordinates retain
their original randomization identity. Example scenarios are `base|rho_100` and
`low|rho_0`; supported scenarios are low/base/high crossed with rho multipliers
0,.01,.1,1,10,100. Only working roots and original replicate IDs0..63 are supported.
The namespace/recipe is fixed; there is no reseeding, query cap or global mode.

Preparation writes `source_states.json` and `inputs.json`. Source generation
supports every main index1..10 but runs only the selected sessions through their
last requested unpaid root. Genuine checks, practice and baseline ES advancement
are retained. Unneeded paid/exhaustion forks are omitted; their action-counter
increments are reserved so later baseline IDs and timestamps stay unchanged.
`source_states.json` explicitly declares `selected_working_roots`, not a complete
source panel or completed sessions. The existing full-panel native generator is
unchanged. Prepare and check share this selected-source adapter; the checker
still reconstructs schedule and prior mathematics independently. Production writes
`<condition>_v<variant>_m<main>_r<replicate>_<profile>_rho_<multiplier>.ndjson`
and then `reference.json`. Each NDJSON file contains a trial header, initial
decision, latent pair, paid/decision pairs and a final history. A decision embeds
both full100-report panels, distinct branch/observed posterior bits, selected/raw
backups and root bound annotations. The reference retains the roots, reference
rate, final histories and SHA256 of every raw public row excluding its newline.
These public transport identities are not historical manifests or RNG inputs.

The checker regenerates source and independently reconstructs the existing
records, without repeating production. It checks both exact recorded-operand
backups and independently reconstructed full100 backups/policies, including
discrete action/tie agreement. Its price comes from its own reference calculation,
not the approximately compared reported reference. `verification.json` reports the exact
selected scope, numerical errors and completion. Missing/extra/duplicate records,
changed maps/settings/keys, nonfinite values and incomplete output are rejected.
Numerical contradictions remain unavailable, not successful STOP outcomes.
Invalid inputs and numerical noncompletion return exit2; no partial directory
constitutes a complete result. Expected utility, combined GPA, time-priced
objective and scalar realized outcomes remain separate fields.

The numerical reference is Python3.10.9/NumPy1.23.5/SciPy1.10.0; use
`native_reference_environment.yml` and `native_reference_constraints.txt`.
The CLI fixes numerical library threading before imports. Exact probability bits
are environment-sensitive; no cross-platform bitwise promise or historical
acceptance claim follows from a successful check. The two mathematical routes
share NumPy and PCG64. This route excludes person/global reductions, human
inference, new question-time charges and validation under the capped task.

## Personal-Time Reference

`reproduce_personal_time.py` regenerates the native source roots, computes
personal-time-priced initial decisions and checks them with a separate evaluator.

```bash
python scripts/reproduce_personal_time.py all --only C3:0:1,C5:0:1 --output results/personal_time/selected
python scripts/reproduce_personal_time.py all --full --output results/personal_time/full
python scripts/reproduce_personal_time.py examples --output results/personal_time/examples
```

The full recipe has 450 roots and 100 acquisition margins from the 50
variant-zero roots. `prepare`, `produce` and `check` can run separately with
the same selection and output directory. Compatible completed outputs are
verified and reused. Use separate directories for different selections.
Only a complete independently checked roster produces `finite_reference.csv`;
selected checks remain explicitly partial. Other outputs include
`independent_check.json`, `aggregate.json` and `acquisition_margins.csv`.
These are expected endpoints, not sampled realized outcomes or Monte Carlo
precision estimates. The four `examples` distinguish expected-GPA equality
from raw-surplus equality. See the [notebook](../notebooks/finite_tutoring/personal_time_reference.ipynb)
for the reference environment and scientific scope.

`reproduce_personal_time_sensitivity.py` extends the same original model across
six fixed absolute prices. It generates native inputs, produces expected stops
or actual on-policy trajectories, then independently reconstructs the decisions,
streams, state transitions and whole-person/equal-schedule summaries.

```bash
python scripts/reproduce_personal_time_sensitivity.py all --only C3:0:1,C5:0:1 --output results/personal_time_sensitivity/selected
python scripts/reproduce_personal_time_sensitivity.py all --full --output results/personal_time_sensitivity/full
```

Use `prepare`, `produce` and `check` separately to resume the same selection.
The recipe fixes prices 0, .00001, .0001, .001, .0031622776601683794 and .01;
the full comparison has 450 roots per price. Its 1,860 expected-only endpoints
and 840 realized histories must not be pooled as 2,700 realized observations.
`finite_sensitivity.csv` is emitted only with complete condition coverage.
`trial_rows.json`, `person_rows.json`, `aggregate.json` and
`independent_check.json` retain the checking scope and denominators. Partial
selections are diagnostics. Original proxy durations and random laws are fixed;
finite conditional utility is not exact ex-ante utility or human calibration.

## Allocation And Welfare

`analyze_personal_time_allocations.py` reads independently checked six-price
policy outputs. It does not select new actions or rerun the policy.

```bash
python scripts/analyze_personal_time_allocations.py --input results/personal_time_sensitivity/full --output results/allocation_welfare --figures
```

The analysis writes every target's fixed payoff, 30 complete-cell summaries,
rank-oriented coefficients, four matched allocation distances and logical-A
amounts with both initial needs. A separate scalar utility and centered
least-squares calculation checks the numerical reduction. The full figure
option requires all 2,700 endpoints; partial inputs retain partial status.
Historical provenance and report layouts are not scientific inputs.

`analyze_true_need_allocations.py` adds a separate true-need analysis to the same
checked policy input:

```bash
python scripts/analyze_true_need_allocations.py --input results/personal_time_sensitivity/full --output results/true_need --full
```

Outputs include `true_need_schedules.csv`, `true_need_conditions.csv`,
`c3_paired_decomposition.json`, `c5_selected_rules.json` and source-linked
`trial_metrics.json`/`source_check.json`. `fixed_outcomes/` preserves the existing
endpoint admission and original diagnostics. Exact true-need ties, full-rank
requirements and the initial-budget denominator are explicit; missing/rank-
deficient fits are unavailable, not zero. Error summaries are sample SD across
nine fixed schedules, not confidence intervals. The C3 decomposition is
descriptive, and C5 counts read the saved terminal routine, not a benchmark guess.
Omit `--full` for explicitly partial inputs; partial runs do not become full
2700-endpoint evidence. No policy is rerun by either analysis command.

## Magnitude Composition and Precision

The pure candidate API is
`src.tutoring_statistics.magnitude_composition.compose_family(records)`.
The [notebook](../notebooks/statistical_methods/magnitude_composition_and_precision.ipynb)
shows the exact four-comparison input/status schema and its scientific limits.

```bash
python scripts/plan_monte_carlo_precision.py --output results/magnitude_precision
Rscript --vanilla scripts/read_monte_carlo_precision.R results/magnitude_precision results/magnitude_precision_independent python3
```

Use the pinned Python 3.10.9/NumPy 1.23.5/SciPy 1.10.0 and R 4.2.2/jsonlite 1.8.8
environment described in the statistical notebook guide. The optional final
reader argument selects Python only for SHA-256. The reader independently
enumerates with R qbeta/dbinom. Both output directories must be new with an
existing parent. Producer outputs are binding.json, trace.csv and result.json;
the reader writes independent_trace.csv and independent.json. Altered sources,
inputs, runtime metadata or incomplete results are rejected. Numerical
agreement validates this planning calculation, not magnitude calibration,
population power or recruitment adequacy.

## Conditional Mixed-Model Statistics

`reproduce_conditional_statistics.py` calls the original null, paired-coverage
and direct-fit-power producers and independent readers. `plan` is read-only;
numerical work requires `--execute` and an explicit selection.

```bash
python scripts/reproduce_conditional_statistics.py plan
python scripts/reproduce_conditional_statistics.py run --execute --family null --ids 0 --output results/conditional_statistics
python scripts/reproduce_conditional_statistics.py run --execute --family paired --ids 0 --output results/conditional_statistics
python scripts/reproduce_conditional_statistics.py run --execute --family power --ids 0,1,2 --output results/conditional_statistics
```

`--full` instead of `--ids` selects the original 24,000, 10,000 or 80,000
inputs respectively. These settings reproduce declared populations; they are
not interchangeable sample-size knobs. Disjoint ordinal selections can be
combined by `aggregate --execute --family FAMILY --output DIRECTORY`.
Full and partial aggregates are named separately. Actual input generation,
R fits, independent RDS/matrix readback, guarded unavailability and original
seeds are preserved. Compatible resumes reuse committed fits without redraws.
See the [statistical-methods guide](../notebooks/statistical_methods/README.md#mixed-models-paired-coverage-and-direct-fit-power)
for Python/R/Node dependencies, installation, output details and limitations.

`reproduce_statistical_comparisons.py` preserves the distinct baseline,
saved-fit diagnostic and fresh cluster-robust comparison populations:

```bash
python scripts/reproduce_statistical_comparisons.py --family baseline
python scripts/reproduce_statistical_comparisons.py --family baseline --stage all --execute --limit 1 --output results/statistical_comparisons
python scripts/reproduce_statistical_comparisons.py --family diagnostic --stage all --execute --limit 1 --output results/statistical_comparisons
python scripts/reproduce_statistical_comparisons.py --family fresh --stage all --execute --limit 1 --output results/statistical_comparisons
```

Use `--full` to select each original 40,000-, 480- or 26,000-input roster.
Baseline and diagnostic share an output root so the diagnostic reuses the
same saved fits; the fresh population has its own cache namespace and seeds.
The [comparison notebook](../notebooks/statistical_methods/inference_comparisons.ipynb)
also calls the no-fit synthetic H8/H9 percentage-reporting interface. These
conditional comparisons do not establish a human-data method or cap20 validity.

## Joint Magnitude And Interval Comparisons

`reproduce_joint_and_interval_statistics.py` analyzes committed outputs from
`reproduce_magnitude_study.py`; it does not generate responses or fit models.
Its four modes require different original input populations:

| Analysis mode | Upstream magnitude mode | Full input count |
| --- | --- | --- |
| `joint_saved` | `saved_power_core` | 16,000 |
| `joint_fresh` | `fresh_joint_validation` | 10,645 |
| `oracle_s1` | `saved_coverage_s1` | 2,000 |
| `coverage` | `fresh_coverage_validation` | 4,258 |

The [magnitude notebook](../notebooks/statistical_methods/magnitude_validation_and_power.ipynb)
provides the complete upstream input/fit commands, including original sparse
power ordinals. For example, with matching fresh-joint inputs already produced:

```bash
python scripts/reproduce_joint_and_interval_statistics.py --mode joint_fresh --input results/joint_inputs --output results/joint_analysis --start 0 --count 5
python scripts/reproduce_joint_and_interval_statistics.py --mode joint_fresh --input results/joint_inputs --output results/joint_analysis --all --execute
python scripts/reproduce_joint_and_interval_statistics.py --mode joint_fresh --input results/joint_inputs --output results/joint_analysis --aggregate results/joint_analysis/summary.json --execute
```

Without `--execute`, the command prints its plan only. `--start`/`--count`
select positions in the original roster; `--ids` accepts a JSON file of exact
original ordinals. Compatible commitments are reused; a changed scientific
source or input law is refused. Aggregation independently checks the exact
completed roster and preserves unknowns and partial denominators.
The `coverage` mode additionally uses the pinned KR packages in
`src/tutoring_statistics/data/interval_environment.json`. These candidates and
simulation oracles are not selected human-data methods.

## Paired Gamma Diagnostic

The Python-only producer and independent scientific reader use public inputs:

```bash
python scripts/reproduce_paired_diagnostic.py produce --batches 0 39 --output results/paired_gamma/producer
python scripts/reproduce_paired_diagnostic.py read --input results/paired_gamma/producer --output results/paired_gamma/reader --require-full
```

This explicitly opts into the fixed500 reproduction. For a selected250 check,
use `--batches 0` or `--batches 39` and omit `--require-full` on readback.
Each selection retains250-shaped full C1-C5 draws before C4 extraction; batch
size and seed are not configurable. Every output directory must be new.
`--config` defaults to the public `tutoring_calibration_v01.json`; changed
Gamma-law parameters are rejected.

The reference runtime is Python3.10.9/NumPy1.23.5/SciPy1.10.0; use the existing
`configs/native_reference_environment.yml` and preserve its versions with
`configs/native_reference_constraints.txt`. It differs from the earlier
calibration environment. Cross-platform bitwise equivalence is not promised.

Producer outputs are `batch_<id>.npz`, `cases_<id>.json`, `plan.json`,
`tests.json`, and `summary.json`. The reader emits `independent_cases.json`,
`independent_tests.json`, and `summary.json`. Summaries are written last;
incomplete, duplicate, malformed or inconsistent scientific records are rejected.
`selectedComplete` does not imply `fixed500Complete`.

The reader also supports original `historical-gamma-diagnostic-v01` producer
packets through the same `read` command, checking their scientific records
without modifying them. Its numerical checks do not authenticate the original
runtime. New inputs are generated from the fixed recipe. Agreement does not
establish Type-I/coverage validity, repair historical failures or validate cap20.

## Native-State Calibration

`reproduce_native_calibration.py` provides three portable stages:

```bash
python scripts/reproduce_native_calibration.py prepare --prepared results/native/prepared
python scripts/reproduce_native_calibration.py run --prepared results/native/prepared --output results/native/smoke --mode smoke
python scripts/reproduce_native_calibration.py summarize --prepared results/native/prepared --output results/native/smoke --mode smoke
```

Preparation generates all source/lookup/truth inputs. Full mode selects all 40
subcases and 40 batches each, preserving 250 attempts per batch. `--workers` runs
independent cells; `--cell` and `--batch-id` select stable resumable units. A
cell has one writer; each completed batch is committed after content validation.
Only one CLI invocation may own an output directory at a time; use `--workers`
for concurrent cells. Repeating
the command reuses compatible completed batches; different code/runtime or
inputs are rejected. After a process crash, inspect its `.writer.lock` before
removing it; never remove a live writer's lock. A fresh preparation directory is
required when preparation was interrupted or source/runtime changed.
`prepare --source-states FILE` may reuse previously generated source states;
their complete finite-state reconstruction is still checked before building
the lookup and truths. It does not accept a cached lookup as a substitute.

The independent summary writes `summary.json` and `targets.csv`. Smoke remains
PROVISIONAL. Full reference dispositions are 89 PASS, 22 UNAVAILABLE, 7
DIAGNOSTIC_ONLY; do not force a different runtime to reproduce them by rounding
truths or changing thresholds. See the native-state notebook for scope.

The scripts call the implementation in `src/`. They should not contain an independent version of the model.

## General Experiments

`generate_results.py` is the main serial runner. It can generate final-choice comparisons, information-acquisition comparisons, behavioral profiles, parameter sweeps, targeted regime grids, DP diagnostics, Gauss-Hermite diagnostics, and SVG summaries.

```bash
python3 scripts/generate_results.py \
  --preset smoke \
  --sections step7 \
  --output-dir results/smoke
```

`run_parallel_experiments.py` runs the same sections as resumable local shards and combines successful outputs.

```bash
python3 scripts/run_parallel_experiments.py \
  --preset serious \
  --sections regime_grid \
  --regime-grid active_search_equal_outcome_focused \
  --regime-grid-chunks 8 \
  --common-observations on \
  --max-workers 4 \
  --output-dir results/active_search_grid
```

`summarize_results.py` creates a compact Markdown summary from existing result folders without rerunning simulations.

`reproduce_gaussian_reference.py` runs the identified historical Gaussian grids
in an isolated extraction of scientific source from a pinned Git commit. Select
one of its six `--recipe` values and `--mode smoke|full`; `--prepare-only` extracts
and prints the command without calculating. Full recipes preserve the original
120/1200 episodes, 500 VOI draws, common streams and grid-specific partitioning.
Use a full Git clone and a fresh output directory. This does not replace the
current Gaussian solver or promise bitwise results across numerical runtimes.

## Scientific Diagnostics

- `check_observation_streams.py`: verifies that observations and realized utility use the same episode-specific hidden state
- `analyze_approximation_active_search.py`: analyzes paired approximation-method results and the constructed active-search benchmark
- `analyze_active_search.py`: builds objective, information-value, confirmation, and solver-comparison analyses
- `generate_active_search_report.py`: validates collected inputs and creates the corresponding HTML report package
- `combine_method_comparison_results.py`: strictly combines episode-level method-comparison tasks

Expected average utility is the performance measure. True-outcome, allocation-distance, and information-acquisition fields are behavioral diagnostics.

## Structured Evaluation Workflows

The following scripts provide reproducible setup, execution, collection, and validation for larger analyses:

- `active_search_evaluation_workflow.py`: oracle, active-search discovery, fixed-budget, confirmation, and held-out solver families
- `run_method_comparison_task.py`: one checkpointed approximation-method comparison task
- `combine_method_comparison_results.py`: combine completed method-comparison task outputs
- `run_scarcity_public.py`: portable object-, development-, and confirmation-stage scarcity evaluation

## Scarcity Analysis

The implementation is in `src/experiments/scarcity.py` and
`src/experiments/heuristic_map_report.py`. `run_scarcity_public.py` is the portable runner
for object, development, and confirmation summaries; the corresponding reproduction
notebook exposes its smoke and serious/full configurations.

The active-search workflow exposes its operations through `--help`. A typical pattern is:

```bash
python3 scripts/active_search_evaluation_workflow.py create --help
python3 scripts/active_search_evaluation_workflow.py run-task --help
python3 scripts/active_search_evaluation_workflow.py progress --help
python3 scripts/active_search_evaluation_workflow.py collect --help
```

Generated outputs belong under `results/` and are ignored by Git.

## Finite Tutoring Analyses

- `validate_tutoring_design.py`: baseline five-condition validation and allocation-grid sensitivity.
- `validate_tutoring_design_revision.py`: the fixed C3 prior revision, independent confirmation and fixed-initial-rule comparison.
- `validate_allocation_identifiability.py`: C2 group responsiveness and individual predictive classification under declared synthetic noise.
- `audit_tutoring_model_bridge.py`: deterministic finite-support, Gaussian-reference and affine-GPA audit.
- `reproduce_finite_tutoring.py`: paired cap20/budget-only episodes, initial
  diagnostics, terminal-time sensitivity and full-affordable-horizon numerical
  bounds. Stages regenerate intermediate paired data from the scientific
  configurations. Terminal sensitivity is conditional on the supplied
  old-policy terminals, not a newly
  simulated cost-aware policy. Computational refinement limits are not query caps.

- `reproduce_finite_auxiliary.py`: `source-panel` produces the exact ENGAGEMENT
  schedules, JS parity and geometry; `time-tables` and `bounds-tables` read
  generated finite stages and produce scoped descriptive summaries. Node.js
  is needed only for `source-panel`; use fresh output directories.

## Expected-GPA and Nominal Analysis

`reproduce_expected_gpa.py targets` generates the working budget-only initial
allocation-target panel. `power` generates 24 conditional sample-size references
and a readable summary. `analyze --trials PATH` accepts synthetic raw histories,
reconstructs posteriors and targets, and applies the fixed nine primary tests
plus one nonprimary diagnostic from `expected_gpa_analysis.json`. All subcommands
require `--output` pointing to a new directory. See the expected-GPA notebook
for input format and scope. This is not full native-state calibration, a human
data adapter, or a new cap20 validation.

## Saved-Result Diagnostics

Start with [saved_coverage_and_contrasts.ipynb](../notebooks/statistical_methods/saved_coverage_and_contrasts.ipynb).
The existing `reproduce_conditional_statistics.py run --family power` creates
the scientific inputs if a new reproduction is intended: ordinal32 for the
single fit, or ordinals `40*(rep-1)+32`, rep1..2000, for coverage. This is actual
input production and fitting, not a saved-only check. Both operations are
explicitly disabled by default in the notebook.

For existing public output, `diagnose_saved_coverage.py prepare-public` takes
`--aggregate`, `--events-directory` and `--output` to bind the complete target.
`diagnose --request INPUT --output RESULT` computes its diagnosis;
`read_saved_coverage.py --request INPUT --producer-result RESULT --output PROOF`
independently admits and reduces the same original intervals. The target can be
complete while its parent grid is partial. Missing raw endpoints or target
members are errors, not reconstructed or excluded observations.

`reproduce_saved_fit_magnitude.py prepare --reproduction-root ROOT --output INPUT`
binds the existing fixed target's spec/manifest/model. `compute --input INPUT
--output RESULT --rscript Rscript` calculates the eight contrasts; `verify
--input INPUT --producer-result RESULT --output PROOF --rscript Rscript`
independently compares them using the R packages. R4.2.2, the
[reference package versions](../configs/conditional_statistics_environment.json)
and GNU `sha256sum` are required. Neither saved-only command generates inputs
or fits a model. Use a new output destination; partial/failed artifacts remain
available for inspection rather than being overwritten.

For authenticated historical archives, coverage `prepare-historical` instead
takes `--aggregate`, `--independent` and `--summary-index`; optional
`--relocations` is a JSON list of `originalPath`/`localPath` objects. Saved-fit
`prepare --historical-request FILE` optionally takes `--locations`, a JSON map
from original descriptor paths to current absolute paths. These resolve the
same original bytes without editing historical manifests or proofs. They do
not turn old results into newly produced public artifacts. Keep archive inputs
outside the source tree; no private archive is bundled with the package.

Coverage diagnosis is descriptive and preserves the historical .9395 warning.
The eight-contrast check applies to one saved object, not population magnitude
calibration, power or a human-analysis method. The fresh-public numerical route
and historical-input readback have distinct verification scopes.

## Historical Statistical Analyses

- `reproduce_tutoring_statistics.py`: inference examples, conditional planning,
  known-bound calibration and variance-adaptive calibration. Select
  `--analysis inference|planning|bounded|variance-adaptive` and
  `--mode fixture|smoke|full`, with `--output` specifying the result directory.
  Scientific context is generated from source rather than stored results.
- `calibrate_tutoring_methods.py`: the historical 30-cell Student/Welch
  calibration with `--mode smoke|full` and checkpointed `--resume`. It writes
  `all_criterion_failures.csv`; a completed run does not imply all criteria pass.

Fixture mode tests wiring only. Smoke mode uses the first full-run batch rather
than a new independent evidence set. Pure schedule generation requires Node.js.

## Magnitude Validation And Power

`reproduce_magnitude_study.py --mode fresh_validation|saved_power_core` prints the
fixed scientific plan without computation. `--execute --output DIRECTORY`
requires an explicit selector: `--all`, `--ids JSON_FILE`, or zero-based roster
positions `--start N --count K`. `--workers` controls process-level concurrency.
Saved power additionally requires `--power-directory` pointing to committed
outputs of `reproduce_conditional_statistics.py`. It does not fit them again.
`--aggregate NEW_JSON` checks committed inputs and produces independently checked
summaries; incomplete selections remain explicitly incomplete. Use the thematic
[notebook](../notebooks/statistical_methods/magnitude_validation_and_power.ipynb)
for the complete source-generating chain and numerical requirements.

The optional `--verify-input JSON --execute --output NEW_JSON` interface checks
one explicitly bound supplied fit's arithmetic without new observations or fits.
It does not authenticate the generating law, historical acceptance or campaign
membership. Preserve all output evidence after failures; never replace missing
technical results with statistical nonrejections.

## Surplus-Primary Role Mapping

The expected-GPA notebook calls `map_h6_h7_surplus.py fixture --output DIRECTORY`
to reconstruct the original deterministic 25-person algebra recipe. Then
`map_h6_h7_surplus.py map --analysis RESULT_JSON --output NEW_JSON` maps four
unchanged nominal results to prospective surplus-primary/expected-GPA-secondary
roles. `read_h6_h7_surplus_mapping.py --analysis RESULT_JSON --mapping MAP_JSON
--output NEW_JSON` independently checks that mapping. Existing compatible public
analysis JSON can replace fixture generation. The optional `example` stage writes
a separate four-person illustration; it is not the original fixture. Neither
route establishes native-task calibration, human direction or human power.

## Within-Person Coverage And Midpoint Power

`reproduce_proxy_h10_mapping.py produce/check` authenticates all 2,700 checked
six-price endpoints and verifies the joint slope fits independently. It requires
the original source directory as well as its exported allocation table.

`reproduce_within_statistics.py prepare/produce/check/reduce` provides the fixed
12,129-input coverage and 4,612-input midpoint scenarios. Use `--ids 0,10000`
for the two original coverage cases or `--ids 0,1` for midpoint checks; `--all`
selects the complete original roster. Midpoint preparation accepts either
`--native-midpoint` to regenerate unpaid initial covariates or `--mapping` with
a complete checked mapping. Neither route refits the frozen scenario slopes.
See the [notebook](../notebooks/statistical_methods/within_person_coverage_and_midpoint_power.ipynb)
for dependencies, commands, full settings and output interpretation.

`reproduce_common_t.py prepare/produce/check/reduce` compares the common-t
candidate with within-IUT2 on saved, independently checked coverage outputs.
It does not generate inputs, refit models or rerun the original within estimator.
Preparation takes `--coverage DIRECTORY`; optional `--coverage-source-root`
locates a byte-identical preserved upstream checkout without rewriting receipts.
Use `--ids 0,10000` for selected original cases or `--all` for the fixed12129
population. Reduction with `--full` refuses incomplete membership. Statistical
unavailability, technical unknown and inapplicable events remain distinct.

```bash
python scripts/reproduce_common_t.py prepare --coverage results/within_coverage_selected --output results/common_t_selected
python scripts/reproduce_common_t.py produce --output results/common_t_selected --ids 0,10000 --execute
python scripts/reproduce_common_t.py check --output results/common_t_selected --ids 0,10000 --execute
python scripts/reproduce_common_t.py reduce --output results/common_t_selected --execute
```

Matching completed stages resume without new numerical work. A partial failed
attempt requires inspection rather than automatic rerunning. `reduce --events`
accepts supplied scalar JSONL only and labels it arithmetic, not authenticated
numerical reproduction. Each row contains `ordinal`, `caseIndex`, `caseID`,
`repID`, `analysis` and `endpointUnknown`, as emitted in `record.json:event`.
`aggregate_full.json` or `aggregate_partial_N.json` contains old-first/new-second
paired tables, descriptive rates/intervals and independent reduction readback.
## Standalone Tutoring Preview

`build_tutoring_preview.py --output results/tutoring_preview` builds a fresh
self-contained browser preview from the published fixed recipe and display
configuration. It writes HTML, resolved input and a source/input/output-bound
manifest without numerical policy calculations, generated golden fixtures or
platform adapters. See [the preview guide](../src/tutoring_task/README.md).

## First-Displayed Strategy

`reproduce_first_shown.py produce/check` evaluates the ask-once rule for the
first displayed recipient using prepared strategy-card inputs. Its independent
check and output bind the input and the producer and reader source identities.
This is a fresh ideal-law evaluation, not an automatic replay of historical
trajectories. The [strategy notebook](../notebooks/finite_tutoring/strategy_card_comparison.ipynb)
shows the input and output arguments.

## Synthetic Hypothesis Power

The [synthetic power notebook](../notebooks/statistical_methods/synthetic_hypothesis_power.ipynb)
provides the separate global and five-target simulations and their aggregation.
They are illustrative scenarios, not participant data or a guarantee of power
in a human study. Output files are generated outside version control.

## Conditional Need-Gap Folds

`reduce_figure4_trials.py` checks a content-hashed supplied endpoint dataset,
fits the 30 cells with independent exact-arithmetic readers, and writes an
ignored output. It does not generate trial endpoints or authenticate their
historical origin. The [fold notebook](../notebooks/finite_tutoring/folded_gap_analysis.ipynb)
describes the supplied-input limitation and plotting interpretation; its
[input schema](../notebooks/finite_tutoring/README.md#folded-need-gap-analysis)
specifies the required fields.
