# Finite Task Reproduction

## Operation Costs

[operation_costs.ipynb](operation_costs.ipynb) generates original C1-C5
variant-0/main-1 inputs, literal costed VOC paths at three prices, five
precommitted no-question rules at eight prices, and four C3/C5 ask-once/raw
expectations. It calls the shared [implementation](../../src/design_validation/operation_costs/README.md),
independent readers and CSV routes. The first cell installs the separate
Python 3.11.5 / NumPy 1.24.3 dependencies; Node 22.14.0 is also required.

`RUN=False` and `FULL=False` are safe defaults. The small entry uses C5,
no-question rules and one full-100-report direction, not the whole result set.
`FULL=True` selects all five roots, 15 literal scenarios, 25 noask actors,
200 noask price rows, 40 menu cells, 32 ask-once price rows and 64 ES/raw
contrasts. `WORKERS` operates on disjoint units; numerical threads stay at one.
Re-run the same command to resume missing compatible phases. Checked table
reuse does not rerun policies or require private files.

The final optional cell compares seven precommitted procedures on C3/C5:
42 pairs, 336 pair-price cells and 16 best-set cells. It reads the complete
checked noask and two-direction ask-once outputs without new policy evaluation.
`menu_best.csv`, `pair_prices.csv` and `sufficient_conditions.json` report
structural ties, strict price regions, named-policy personal-overhead thresholds
and sufficient nonnegative symbolic-cost halfspaces. These are finite-menu
comparisons, not a free selection procedure or a global/human optimum.

Prices are exact captured binary64 operands. Canonical external laws,
strict source64 decisions and H-only displayed inputs are separate. Personal
time is not tutoring time. Symbolic unknown durations and their one-second
illustration remain separate; neither is empirical human timing. Literal
searched endpoints are conditional, whereas ask-once values are full ex-ante.

## Coefficient Precision

[coefficient_precision.ipynb](coefficient_precision.ipynb) diagnoses the saved
2,700 endpoints and 270 schedule fits without changing their old OLS estimates.
It also prepares C5 implemented 53-bit laws, moments, design matrices,
signed ranges, high-price population-zero certificates and the original
five-look precision floor. This finite-law preparation is not a canonical
real-exp evaluation or new low-price coefficient estimate.

Use the original Python 3.10 / NumPy 1.23.5 environment with Node 22.14.0,
separate from operation costs. Fresh inputs route through the existing public
personal-time producer; compatible saved diagnosis avoids formal policy
recomputation. The full preparation has 90 roots and 18 design matrices;
small subsets verify interfaces but cannot establish the complete design.
No new policy draws or adopted replacement confidence rule are included.
The final saved-design planning cell compares the old five-look EB necessary
floor with two conditional fixed-single-look sufficient bounds. Independent
adjacent-integer certificates preserve the distinction between planned counts
and actual precision. Root-by-replicate independence, the centered estimator
and complete bounded shares are explicit assumptions. The historical planning
certificate does not itself authorize sampling or report an executed268 campaign;
its non-adoption flag does not describe subsequent project decisions.

## Fixed-Population Projection

[c5_projection.ipynb](c5_projection.ipynb) calls the source implementation for
the supplemental fixed-population projection. Its prospective own-prefix route
is under validation and provides descriptive output only; it does not certify
inference or historical equality. The historical first repetition is
an external content-checked input, not a regenerated seed. The remaining draws,
replay, conditional intervals and redraw have explicit runtime and independence
limitations; a new output is not automatically the historical exact result.
Input preparation can generate report products or consume matching products from
the canonical-law route. All long-running cells are disabled by default.
The separate historical-redraw mode checks a supplied accepted summary and does
not rerun the simulation. The external inputs are not included in this repository;
download them from the [public input folder](https://drive.google.com/drive/folders/1DueektDCojHq0A2SwlM_XKf-OzOvJqHh).
The notebook pins both SHA-256 hashes before use.

## Paper Figures

[paper_figures.ipynb](paper_figures.ipynb) reproduces the original ten-input
figure workflow, not the later 100-attempt folded analysis, with
one shared entry: framework, four-benchmark allocation matrix, realized utility
and initial search, and true-need coefficients with fixed-schedule sample SDs.
It generates original inputs and independently checked six-price outcomes from
scratch, resumes missing records, or reduces existing matching checked results.
Fast redraw validates a sealed complete reduction bundle and runs no policy.
Python 3.10, NumPy 1.23.5 and Node 22.14.0 are required for the numerical chain.
The first cell installs dependencies; computation switches default off. A small
selection checks wiring but cannot claim to reproduce the full four figures.
This personal-time proxy model is distinct from the strategy-card model below.
The framework compares two prices (.001/.01 combined GPA per personal second);
all four plots have PNG and vector-PDF outputs. Companion tables report actual
terminal routines and questions by display slot/logical recipient from checked
state/events. They do not interpret nearest-benchmark stars as executed routines.
An optional `redraw-original` route requires the exact two external original
summary files and labels its output historical, without creating a policy seal.

## Folded Need-Gap Analysis

[folded_gap_analysis.ipynb](folded_gap_analysis.ipynb) conditionally refits
and plots all 30 condition-price cells from supplied trial endpoints or the
separate fresh-generation route described below. The supplied-input route does
not authenticate the endpoints' scientific provenance; the
user must obtain and verify the input separately. The content hash binds bytes,
not the historical policy, source or numerical epoch. In particular the two
saved C5 prices and four newly generated prices use different cohorts. The
notebook defaults to no computation and retains exact rational fit summaries.

The JSON input schema `figure4-trial-rows-v1` contains `cells`, each with
`condition`, `price`, `epoch`, and nine `schedules`. Each schedule has `variant`,
`block`, explicit `replicates`, and 100 `rows`. Rows carry the same condition,
price and epoch plus `variant`, `main`, `replicateId`, `latentDisplayed`,
positive integer millihour `initialBudget`, `nonTie`, `status`, `reason`, and
`higherNeedShare` as a reduced numerator/denominator string pair for non-ties.
Use `complete`/null reason for non-ties and `exact_tie`/`equal_true_needs` for
ties. The dataset must preserve display order and actual input provenance;
this conditional endpoint interface does not replace source-level validation.

The optional fresh generator covers C5 at 0.01 under the public fixed 53-bit
latent law and first-displayed rule, and C1/C3 at 0.01 under prepared root priors
and a fixed equal split. Those two are fixed-action proxies, not adaptive
discoveries. C1/C2/C4 at other prices and C2/C4 at 0.01 recompute current-source
initial stops and refuse roots that ask or stop randomly. Each emits nine checked
100-input schedules as a fragment. C3/C5 lower-price paid search has a separate
per-schedule resumable runner using the current public policy; C5 at 0.001 is
not the historical saved policy. Its producer and reader share specified
finite-task and utility kernels, and unavailable zero-budget endpoints are
refused rather than imputed. The assembly step requires all 30 fragments and
keeps their numerical members distinct. Fresh domains do not reconstruct saved
historical cohorts, and distinct keys do not establish independence. The fresh
route has been checked with synthetic fragments and a limited real-root example;
the complete 30-cell fresh workflow has not been run end to end.

## Fixed-Design Strategy Cards

[strategy_card_comparison.ipynb](strategy_card_comparison.ipynb) regenerates the
original five conditions x nine schedules x ten main trials, evaluates six
allocation/search rules and independently checks their results before producing
30 condition-card summaries. The four immediate rules use displayed guesses;
the fifth asks each recipient once and integrates every report pair. Adaptive
one-more search follows one fixed replicate per root with only budget exhaustion
as its query limit. Its strict binary64 decisions and separate exact-real
external payoff evaluation remain distinct.

Use a separate Python 3.11.5 environment; the first cell installs its packages,
including NumPy 1.24.3. Node 22.14.0 is also required. `RUN=False` and `RUN_PRODUCTION=False` prevent
accidental computation. Full mode has 450 roots; a two-root selection only
checks the entry and cannot reproduce the full summary. Each phase has immutable
source/input bindings. See [CLI usage](../../scripts/README.md#fixed-design-strategy-cards)
for disjoint-root parallelism and output files.

The notebook also provides a separate fixed-A ask-once/lower calculation and
an independently checked fixed-two G partial-contribution calculation. The
latter retains unresolved mass and does not claim a complete Q expectation.
Both use newly generated inputs and distinguish them from historical output.

The separate seven-strategy evidence cell performs a conditional reduction of
a content-hashed external scientific summary. The historical input is not
included or publicly downloadable here. This is not a replay of the underlying
trajectories or a re-proof of the supplied continuous-outcome bounds.

The separate first-displayed six-card menu replaces fixed-A N with F after
independently checking every root of both source calculations. It requires the
complete 450-root roster, refuses unresolved branches, and reports strict
comparisons at 0, 0.0001 and 0.001 together with sufficient price regions.
It keeps the original N workflow separate and does not authenticate arbitrary
saved receipts or claim historical equivalence. A false strict-comparison flag
means the interval does not certify superiority, not that inferiority is proven.

The ideal F3 route asks alternating displayed recipients three times and then
applies G. The finite repeated-report law assumes one fixed latent per recipient
and conditional independence of that recipient's reports. Two fair orders and
100 first-report shards per order are required for a complete root; an incomplete
roster is not ranked. Conditional ideal success is not the actual shared-event
success distribution: without an independently certified failure bound below one,
the actual-source GPA remains at legal full support and its time upper is unknown.
The one-second symbolic grant is illustrative, not measured human timing. Native
display wrappers share their engine. A durable producer prefix can resume at the
reader, while an interruption before the producer summary is durable requires
that shard to be rerun; reducing assumes no external, non-protocol writer changes
the output directory. Validation covers synthetic arithmetic, recovery and one
real-root display pair; a complete shard and 200-shard run have not been executed
for this public route. No F3 historical byte-parity or full 90-root result is implied.
F3 checkpoints bind the complete `src` tree. Checkpoints created with commit
`c725cb3` must be resumed with that checkout rather than mixed with newer source.

The same notebook separately exposes ideal F1 and the four/five-question
perfect-information relaxations for C3/0/1. F1 fairly chooses either physical
recipient, asks once and applies G; it is not the fixed-A or first-displayed
ask-lower rule. Its complete root needs 200 checked events and retains the same
shared-failure and unknown-time boundaries. The other two calculations maximize
realized utility on the full 1,001-point allocation grid after four or five
fees; they are upper relaxations, not F4/F5 policy values or human observations.
Small checks covered one F1 event and one synthetic latent pair at each PI
budget; the complete fresh F1 and PI computations have not been rerun here.
The conditional one-root comparison rechecks the aligned fresh inputs before
reporting F1 versus Q, F1 versus F3, Q versus F3, and each information
relaxation versus Q at zero personal-time price. It does not compare actual
shared-failure outcomes.

The changed-prior screen constructs four C2/C3 variants from the 450 prepared
original roots, keeping physical order and budget while changing the declared
prior parameters and applying the 20-assessment instrument cap. Its separate
root outputs and independent readers feed eight conditional baseline/changed
comparisons. Missing or unresolved roots leave the affected comparisons unknown;
the screen is not an independent holdout. Newly generated values are not the
previously accepted historical result bytes. Small source and aggregation
checks do not establish a complete fresh 360-root/Q run or historical parity.

The parameter-grid screen uses 35 fixed C2/C3 settings and all 150 paired
designs. It keeps known time separate from symbolic operation counts and can
evaluate the declared 0.5, 1 and 2 second members independently. These three
points do not establish robustness over the entire duration interval. Its
price-domain and ranking results are conditional sufficient bounds, not a
global optimum or measured human timing; non-certified assignments remain
unknown. The exact rational 0.001 endpoint is distinct from binary64 0.001.
Any F3 checkpoints created at `7b075f0` bind that full source tree and should
be resumed with that checkout, not mixed with a newer checkout.

Fresh computation needs no cached private scores or reports. The first five
cards retain payoff-support bounds, while adaptive intervals enclose numerical
error, not sampling uncertainty. One adaptive path per root supplies no
within-root MCSE or certified ranking and is not a validated human-study target.

## Baseline Design

Open [design_validation.ipynb](design_validation.ipynb) from a repository checkout. The first code cell
installs the Python package; execution defaults to `RUN = False`.

The notebook calls shared code for the baseline five-condition task, the single
C3 prior revision, corrected C2 synthetic identifiability and the finite/Gaussian
reference audit. Full confirmation uses 1,200 episodes per condition; C2 recovery
uses 1,000 groups of 80 synthetic participants per cell. Screening and confirmation
use their distinct fixed seeds.

The finite task permits at most 20 queries per trial, with integer latent needs
and reports from 1 to 100 and exact discrete Bayes updates. This is not the older
unbounded Gaussian model. Both baseline and revised conditions use this cap.

| Notebook route | Producer and full settings | Generated result family |
| --- | --- | --- |
| Baseline | `validate_tutoring_design.py`, baseline conditions, precision stage, seed 2026091703, 1200/condition, sensitivity enabled | Episodes, initial diagnostics, summary, 1001/2001-grid sensitivity, completion record |
| C3 revision | `validate_tutoring_design_revision.py`, screening seed 2026091901 (30/condition), confirmation seed 2026091902 (1200/condition) | Separate `revised/screening` and `revised/confirmation` validation, fixed-rule comparisons and selection gates |
| C2 identifiability | `validate_allocation_identifiability.py`, baseline conditions, `tutoring_identifiability_validation.json`; screening seed 2026091731 (50 groups of 80), confirmation seed 2026091732 (1000 groups of 80) | Separate `identifiability/screening` and `identifiability/confirmation` group statistics, classification summaries and manifests |
| Model bridge | `audit_tutoring_model_bridge.py`, revised conditions, deterministic | Affine GPA and finite-prior summary, template CSV and manifest |

The stage loops read each stage's own outputs. Confirmation neither overwrites
screening nor turns screening selection into independent evidence. Smoke uses
the baseline smoke recipe, C3 screening and C2 smoke, not full confirmation.

Integrity hashes bind the scientific configuration and numerical engine. The
prior-moment audit uses the revised design; both baseline and revised task
results remain reproducible. See the [configuration index](../../configs/README.md#finite-tutoring-settings).

Generated outputs go to ignored `results/finite_reproduction/`. Use a new output
directory for each execution. Smoke is only a wiring check. Target matches and
group responsiveness are not individual cognitive-rule identification or human
validation; repeated one-step sampling is not a globally optimal adaptive policy.

## Horizon and Terminal Diagnostics

[horizon_terminal_bounds.ipynb](horizon_terminal_bounds.ipynb) calls
`scripts/reproduce_finite_tutoring.py` for three explicitly separate analyses:

| Route | Full settings | Outputs |
| --- | --- | --- |
| Paired horizons | Seed2026100901;400 pairs per six C3/C5 templates | 2400 paired scenarios/4800 paths, capped versus budget-only summaries and27 initial diagnostics |
| Terminal-time sensitivity | 36 initial states;three timing profiles;price multipliers0,.01,.1,1,10,100 | 1800 initial scenarios, reference rate, orientation/break-even diagnostics,43200 conditional scenarios at2400 old terminals and macro counts |
| Numerical bounds | Zero terminal cost;full affordable horizon;600s/100000states/depth6 refinement | 27 initial bounds, six root lower/upper envelopes with complete witnesses/checkpoints,2400 fixed-terminal stopping diagnostics |

These routes regenerate the paired input and reject mismatched or incomplete
panels. Timing profiles are assumptions. Conditional terminal sensitivity is not
a new duration-aware trajectory distribution; numerical statewise bounds do not
certify the preceding myopic policy. The default capped task above is unchanged.

The companion `reproduce_finite_auxiliary.py` generates 45 ENGAGEMENT schedules
with seed2026100902, 216 belief and 1620 outcome parity cases, and 6804 balanced
geometry cases. Its readers consume the raw stages above to produce initial
ledgers, equal-template and working-stimulus summaries, terminal pooling and
compact bounds. Undefined observations keep explicit denominators. Working C1
uses gap1; template pooling is not human schedule weighting. C5 symmetry-derived
bounds stay separate from raw root envelopes. Smoke produces partial diagnostics,
not the complete descriptive tables; full mode generates the complete chain.
All inputs are regenerated from the scientific settings. Cost-aware adaptive
policies are not evaluated here; budget-only nominal inference and native-state
calibration have [separate notebooks](../statistical_methods/README.md).

## Cost-Aware Computation

[cost_aware_computation.ipynb](cost_aware_computation.ipynb) supplies a different
trajectory calculation: repeated one-query decisions over duration-priced
terminal macros. It generates native working roots, follows explicitly selected
stable trial coordinates, and independently checks all report branches, draws,
paid updates, terminal values and root bound annotations. The full100-report
selected-child backup is retained separately from raw maxima.

Source generation follows genuine native checks/practice and baseline ES only
through each session's last selected main (1..10 supported). It restores unpaid
selected roots without constructing irrelevant paid/exhaustion prefixes, while
preserving those forks' action-counter gaps for later mains. The source packet
is explicitly partial; no full-session or full-panel completion is claimed.

The first cell installs the package with reference constraints; substantial work
defaults to `RUN = False`. Use Python3.10.9/NumPy1.23.5/SciPy1.10.0 and Node.js.
Exact probability bits may depend on the numerical build/CPU; numerical agreement
does not authenticate historical execution. The reader shares NumPy/PCG64 but
does not call producer numerical helpers.

The notebook also exposes the [complete study](../../scripts/README.md#complete-cost-aware-study):
five conditions x18 scenarios x9 variants x64 model persons x10 mains.
This yields90 performance groups,36 initial-asking contrasts and2052 other
endpoint/route rows. The full route preserves candidate H6/H7, original frozen
initial slopes, eligibility and person/stratum MCSE; it does not substitute the
later surplus-primary analysis or personal request/read pricing. Completed
shards can be reused without repeating their trajectories. All execution is off
by default and the one-person smoke scope cannot satisfy full-study gates.

See [selected CLI and output layout](../../scripts/README.md#selected-cost-aware-trials).
The selection JSON is the complete declared scope, not a person or campaign
roster. Settings remain fixed; unsupported changes are rejected. Personal
question time is unpriced, terminal time affects the objective only, and exact
exhaustion has undefined share and zero duration. No human inference, global
aggregation, cap20 transfer or global-optimality claim is supplied by the
selected-trial route.

Complete-study aggregation regenerates initial-slope plans in an isolated
single-thread MKL 2021.4 AVX subprocess using the reference environment. It
records the effective dispatch and binary identity; other policy computations
keep their parent runtime. This reference is checked against the historical
frozen plans, not evidence of the original job's unknown dispatch provenance
or a guarantee of identical bits on arbitrary hardware.

## Personal-Time Reference

[personal_time_reference.ipynb](personal_time_reference.ipynb) is a separate
budget-only reference that prices information requests, reading the updated
beliefs and terminal operations. It includes voluntary random termination and
charges forced random choice at exhaustion. Tutoring resource and personal time
are different costs; expected combined GPA and the net objective are reported
separately.

The full recipe generates 45 native schedules and checks 450 expected endpoints:
five conditions, nine equally weighted schedules each, and ten main trials per
schedule. Independent decision reconstruction precedes whole-person aggregation.
It also computes both request margins at the 50 original variant-zero roots.
Adding back only incremental request/read price is not gross information value:
child termination and tutoring opportunity costs remain. Four initial-state
targets compare equal expected GPA with equal mean surplus using the existing
finite mathematical implementation.

The reference does not produce 450 realized histories or a Monte Carlo precision
estimate. Unexpected search/random choices are retained as discrepancies, not
replaced with expected stopping. Full calculations are disabled by default;
small selections check wiring and remain explicitly partial. Source regeneration,
independent checking and outputs do not require a private report or cached
result tables. This reference is not validation under the 20-query cap or final
paper/human-model adoption.

The notebook also calls `reproduce_personal_time_sensitivity.py` for the frozen
six-price comparison: 0, .00001, .0001, .001, .0031622776601683794 and .01 GPA per
personal second. This separate chain produces and independently checks complete
on-policy trajectories when a request is selected. Its 2,700 endpoints contain
1,860 expected-only stops and 840 realized histories; the .01 reference remains
expected-only. Original request/read timing and 20/60-second terminal proxies
are unchanged. A different literal timing model cannot inherit this comparison.

`RUN_SENSITIVITY=False` and `SENSITIVITY_FULL=False` are safe defaults. Full
condition means require all nine whole-ten schedules. Outputs distinguish
posterior expected final utility, GPA, the priced objective, acquisition and
allocation diagnostics; unreplicated schedule-cell MCSE is unavailable. The
finite comparison retains negative/undefined results and establishes neither a
continuous price boundary nor empirical human calibration.

## Allocation And Welfare

[Allocation and welfare](allocation_and_welfare.ipynb) reduces the checked
six-price endpoints without rerunning the policy. It evaluates each saved
allocation at the original target-key true needs, including expected-only
stops. These are fixed model payoffs, not newly observed search trajectories.

Full output contains 30 equal-schedule welfare/search summaries, 24 defined
rank-oriented allocation coefficients, six undefined C5 coefficients and 120
distances to matched equal-split, equal-surplus, expected-utility-optimal and
lower-need allocations. The regression first fits an intercept and slope in
each ten-trial schedule, then equally weights all nine schedules. Tied initial
needs do not identify a higher-need recipient. Distances are not welfare regret.

The same analysis exports both initial logical-recipient means and logical-A
tutoring minutes for the joint statistical projection. That projection is not
the rank-oriented share regression. `RUN=False`, `FULL=False` and
`RUN_POLICY=False` prevent accidental simulation; enable policy generation only
when matching independently checked inputs are not already available.

The separate `RUN_TRUE_NEED` section uses exact simulated true needs rather than
initial means. It excludes exact ties, fits a gap slope and a partial lower-need
slope in each schedule, and reports equal-schedule means and sample SD. Full
reference output has 2700 endpoints, 66 ties and 270 full-rank fits. The reader
also reports the noncausal paired C3 slope decomposition and the saved C5
highest-price rule with displayed/logical recipient counts. It preserves the
original undefined initial-mean C5 slopes. Both analyses reuse the same checked
policy inputs and do not run policies; no private result archives are required.
## Standalone Interface

[`standalone_preview.ipynb`](standalone_preview.ipynb) builds the 14-task
tutoring interface, six-card questionnaire and Other text response from public
source/configuration. It performs no policy simulations. Browser recovery and
export are software checks, not formal study deployment or human findings.

## Finite-Deadline Sessions

The strategy-card notebook provides a conditional finite-deadline entry. Supply
a JSON file describing the complete finite joint reward-duration distributions,
session ticks, costs, contexts, sequence and stationary weights, together with
its SHA-256. The entry compares exact finite-deadline and long-run renewal
outcomes with a separate arithmetic reader. The hash binds bytes, not scientific
provenance. Historical session distributions are not included, and this entry
does not recreate their source trajectory, establish human timing, or validate
the task's adoption. The implementation and CLI require the project dependencies,
including NumPy; the notebook's run flag is off by default.

## Conditional Control Certificates

The strategy-card notebook can reduce an externally supplied, content-hashed
bundle with 14 unique `controlGridRows`. Each row supplies `setting_id` and
`modes` for `joint` and `one_second`; each mode contains a `control` with 25
complete directed `constraints`, `certifiedRegion` and `globalMargin.lower`.
The command independently recalculates the strict region and window minimum.
Supply only scientifically authenticated operands: the hash checks bytes, not
their validity. The historical bundle is not distributed or regenerated by
this route. `scripts/plot_conditional_controls.py` draws the resulting local
JSON without uploading it; its plotting coordinates are approximate and exact
endpoint openness remains in the JSON. These are conditional certificates,
not human timing, historical actor replay or a global optimum.

The separate cohort entry accepts a caller-supplied scientific bundle and a
separately hashed complete roster. Its guarantee tiers and representative are
conditional on that roster and on externally authenticated sources and costs;
matching hashes do not independently authenticate either. It was checked
against 16 received source-defined design pairs, where the report-width-2
candidate was the representative of a tied guarantee. This does not reproduce
unresolved alternatives, historical simulations, or a global optimum.

For varying both environments, the pair-cohort entry uses a complete
caller-supplied, separately hashed roster and explicit `C2|...||C3|...`
identities. It retains the earlier single-C3 entry separately. The pair reader
checks strict comparisons and conditional guarantee rankings under both tariff
modes. Its actual-data check covered 32 source-defined pairs; scientific source
authentication, omitted costs, and unprocessed alternatives remain separate.
