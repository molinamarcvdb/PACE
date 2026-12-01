# PACE artifact

PACE enforces a per-client differential-privacy cap in buffered asynchronous
federated learning against a malicious aggregation server. A committee of
privatisers (its members) certifies each buffer, adds noise calibrated to its
honest members and commits every client's charge before it helps open the
aggregate.

This repository holds:
- the Rust implementation of the protocol (`native/pace/`), with its tests,
  benchmarks, SageMath cross-checks and Python bindings;
- a TLA+ model of the release vote and the TLC logs of every run reported in
  the paper (`native/pace/tla/`);
- the Python simulator, accountants and training code for the three workloads
  (`asyncddp/`);
- the runners, launchers and analysis scripts behind every table and figure;
- compact copies of the runs those numbers are read from (`results/`).

The proofs are in the paper's appendices.

## Layout

| Path | Contents |
|---|---|
| `native/pace/` | Rust implementation: field, Shamir sharing, ring-LWR and hash masks, exact discrete Gaussian, Rényi accountant and policies, committee protocol with voting views, server, TCP members and link emulator, benchmarks, Python bindings (`pace_native`). See `native/pace/README.md`. |
| `native/pace/tla/` | TLA+ specifications of the single and two-phase votes, the TLC configurations, and `tlc-logs/` with the output of each run in Table 9. See `native/pace/tla/README.md`. |
| `native/pace/sage/` | Independent SageMath recomputation of the arithmetic (160 checks) and the lattice-estimator inputs and outputs for the parameter sets. |
| `native/lazer_demo/` | LaZer experiments behind the input-proof cost in Appendix K. |
| `asyncddp/` | Python package: asynchronous FL simulator, federated EMNIST, CIFAR-10/MobileNet and Sent140/Gemma pipelines, RDP and PLD accountants, committee policies, bridge to the Rust committee (`rust_committee.py`). `asyncddp/prototype/` holds the modules the LaZer benchmark needs. |
| `scripts/runners/` | Experiment drivers. |
| `scripts/launchers/` | The shell queues that produced the paper's runs, with machine-specific paths replaced by `<repo>` and `<project>`. |
| `scripts/analysis/`, `scripts/plotting/` | Scripts that turn runs into the paper's numbers and figures. |
| `tests/` | Python tests (accountants, simulator, policies, Rust bridge, figure inputs). |
| `results/summaries/` | Small outputs: script printouts, the ablation summary, benchmark and network JSONL, LaZer timings. |
| `results/runs/` | Compressed run archives (about 75 MB). `scripts/unpack_results.sh` extracts them into `results/<name>/`. |

## Setup

Python 3.11 or later, a stable Rust toolchain (tested with 1.94), and
optionally SageMath with the lattice estimator for `native/pace/sage/`.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e '.[federated-data]'          # add ',finetune' for the Gemma pipeline
pip install maturin
(cd native/pace && maturin build --release --features extension-module \
   && pip install target/wheels/pace_native-*.whl)
scripts/unpack_results.sh
```

Data are downloaded on first use. Federated EMNIST comes from the TFF public
bucket with a checked SHA-256 (`asyncddp/federated_emnist.py`), and CIFAR-10
through torchvision. Sent140 and the Gemma 4 E2B weights come from Hugging Face
(the weights need the model licence to be accepted). `build_sent140_cache.py`
caches the frozen layers. The canary audit builds cached CIFAR-10 (ResNet-18)
and DBpedia (DistilBERT) features in `./data/` (`asyncddp/simulator.py`).

## Quick checks (minutes, laptop)

```sh
(cd native/pace && cargo test --release)   # 82 tests: 20 unit, 38 protocol, 12 attack, 10 view, 2 TCP
python -m unittest discover -s tests -t .  # 75 tests (4 skip without datasets)
python scripts/analysis/accounting_constants.py
python scripts/analysis/requirement_necessity.py
(cd results/emnist && python ../../scripts/analysis/v2_tables.py)
(cd results/emnist && python ../../scripts/analysis/emnist_extra_tables.py)
python scripts/analysis/finetuned_tables.py
python scripts/analysis/rust_cmp.py
python scripts/analysis/overnight_20261130.py
python scripts/analysis/analyze_ablation_sweeps.py results/ablations/ablations-20261112 \
       results/ablations/ablations-nK-20261112 --json /tmp/ablation_summary.json
```

Each printout is shipped in `results/summaries/` for comparison.

## Paper items

The archives hold every run behind the paper's numbers. They are compact:
the runners' per-upload lists, attempt logs and writer splits are dropped,
and per-release lists are replaced by their means. The scripts below read
only the fields that are kept. **Every DP runner must be called with
`--accountant v2`** (filter at δ = 7.9e-6, Canonne–Kamath–Steinke conversion
at order 3), as the launchers do. The default `v1` is kept only to reproduce
older studies.

| Paper item | Regenerate the runs | Derive the numbers | Shipped data |
|---|---|---|---|
| Section 3.3 and Table 2 (σ = 1.324, ε = 9.73, 25.77 without R1, 11.67 and 12.47 under revealed participation) | — | `scripts/analysis/requirement_necessity.py`, `accounting_constants.py` | `scripts/benchmarks/requirement_necessity.json` |
| Section 6.2 and Fig. 2 (canary ROC by latency tertile; 16 charges, ε ≤ 9.86, 8.99 under PLD) | `run_gdp_rdp_param_canary_scaled.py` (shadow pool, `DATASET=cifar10_pretrained` or `dbpedia`), then `run_intermediate_canary_audit.py` with `ONLY_CONDITION=pld_population` (`run_pld_population_both.sh`) and `ONLY_CONDITION=rdp_filter_v2` | `scripts/plotting/plot_two_dataset_roc.py --results-dir results/audit --population-source controlled --layout enforcement --enforced rdp_filter_v2`; rates and bounds: `audit_tertile_bounds.py`; ledger statistics: `summarize_pld_trajectories.py` (inputs from `run_privacy_spend_trace.py`); filter values: `accounting_constants.py` | `runs/audit.tar.gz`, `summaries/audit/` |
| Section 6.3 and Table 4, active-server enforcement (every scripted attack at m = 4 to 32) | — | `cd native/pace && cargo test --release` (`tests/attacks.rs`, `tests/views.rs`, `tests/protocol.rs`) | — |
| Section 6.3, Rust committee in the training loop (identical schedules, charges and retirements; accuracy within the seed-to-seed spread) | `run_rust_committee.py --all --accountant v2` (with `--q 1`) | `scripts/analysis/rust_cmp.py` | `runs/rust_in_the_loop.tar.gz`, `summaries/rust_in_the_loop/` |
| Section 6.3, lattice estimates (143 and 317 bits) | `native/pace/sage/estimate_profiles.py`, `estimate_large.py` | — | `native/pace/sage/estimate_*.json` |
| Table 5, EMNIST rows except anytrust | `launchers/v2_queue.sh`, `v2_after.sh` (`run_capacity_policy.py`, `run_reference_baselines.py`) | `scripts/analysis/v2_tables.py` | `runs/emnist.tar.gz`, `summaries/emnist/v2_tables_output.txt` |
| Table 5, EMNIST anytrust rows; Sections 1 and 6.4, gaps of 3.4–7.2 points | `launchers/anytrust_launch_20261112.sh` (`--variance-ratio 2` and `3`) | `scripts/analysis/emnist_extra_tables.py` | `runs/emnist.tar.gz` |
| Table 5, MobileNet and Gemma rows; Sections 1 and 6.4, fine-tuned gaps (within 0.7 of a TEE, 0.9–1.2 ahead of anytrust on Gemma) | MobileNet: `tune_then_final.sh`, `amended_then_all.sh`, `honest_launch_20261112.sh`, `anytrust_launch_20261112.sh`. Gemma: `gemma_overnight.sh`, `gemma_honest_np_20261112.sh`, `gemma_anytrust_counts_20261113.sh`; Gemma population calibration: `overnight_20261130.sh` stage 1b (`run_mobilenet_regret.py`) | `scripts/analysis/finetuned_tables.py` | `runs/mobilenet.tar.gz`, `runs/gemma.tar.gz`, `runs/overnight-20261130.tar.gz` (`gemma_popcal`), `summaries/finetuned_tables_output.txt` |
| Section 6.4, fixed counts and recalibration (counts 17/20/23/28 against 40, with departures; PLD-accounted counts at variance ratio 0.88; q = 1) and Appendix I | `run_capacity_policy.py --arms fixed17,fixed20,fixed23` (`v2-smallcounts`); `pldcount_launch_20261112.sh` (`--variance-ratio 0.88`); `v2_queue.sh` step `q1` | `emnist_extra_tables.py`, `v2_tables.py`, `finetuned_tables.py` | `runs/emnist.tar.gz`, `runs/mobilenet.tar.gz`, `runs/gemma.tar.gz` |
| Section 3.4, honest-majority ingress (377 MiB for the Gemma adapters, crossover near 35,000 parameters, 18,000 at ring degree 4096) | — | computed in the text and in Appendix H (4Kp bytes) | — |
| Section 6.5, Table 11 and Fig. 4 (release time, upload size) | Table 11 as printed: `cargo run --release --bin bench -- --profile pace128-ring --m-app 16777216 --m 8,16,32 --d 1024,10766,45054 --k 200 --reps 3` and `--profile pace128-ring-large --m-app 16777216 --m 8 --d 1000000` (Oct 29). Final code: `launchers/costscan_final_20261116.sh` (same grid, the Fig. 4 sweep and the network sweep) | medians over the three repetitions; Fig. 4: `scripts/analysis/plot_cost_scaling.py --bench results/summaries/cost/final-20261116/bench_scaling_large.jsonl --out FIG` | `summaries/cost/final-20261116/` (final code); `summaries/cost/review-bench-20261029b/` (Table 11 as printed); `summaries/cost/costscan-20261110/` (intermediate) |
| Section 6.5 and Appendix H, networked releases (3.2 s at a 50 ms round trip, 18 s for the Gemma adapters, 27 MiB per member at ring degree 8192, 14 MiB at 4096) | `launchers/costscan_final_20261116.sh`, `costscan_final_rerun_20261116.sh` (`netbench --digest-admission 1`); earlier: `netscan_run.sh`, `netscan_rerun.sh` | medians of `wall_ms` and `to_each_member_mib` | `summaries/cost/final-20261116/netbench.jsonl`; earlier `summaries/cost/netscan-20261111/` |
| Section 6.5 ("same time at d_p = 1") and Appendix H, larger buffers and silent members (K = 1000: 64 and 128 MiB, 12 and 68 s at 50 ms; m = 32 with 9 silent: 21 and 72 s) | `launchers/overnight_20261130.sh` stage 2 (`netbench --offline N --d-p N`) | `scripts/analysis/overnight_20261130.py` (netbench part) | `runs/overnight-20261130.tar.gz` (`netbench.jsonl`), `summaries/overnight-20261130/` |
| Appendix B, Table 7 (validation accuracy) | as Table 5 | `v2_tables.py` (validation columns) | `runs/emnist.tar.gz` |
| Appendix D and Table 9 (TLC model checking of the single and two-phase votes) | `native/pace/tla/README.md` ("Running TLC"), queues `tlc-logs/tlc_queue*.sh` | the final lines of each log (distinct states, "No error has been found", or the violated property for the over-bound controls) | `native/pace/tla/tlc-logs/` |
| Appendices G and I, accounting constants (filter multipliers 1.43/1.51/1.63/1.89, PLD 1.34/1.42/1.53/1.77, ratio 0.88; 40 charges: 10.00 at order 3, 9.94 at the best real order, 9.16 under PLD; q = 1: 3.46) | — | `scripts/analysis/accounting_constants.py` | `summaries/accounting_constants_output.txt` |
| Appendix G, tuning and per-variance tuning | the tuning stages of `tune_then_final.sh`, `vartune_launch_20261113.sh`, `gemma_overnight.sh`, `gemma_honest_np_20261112.sh` | inline in those launchers (`selection.json`) | `runs/mobilenet.tar.gz` (`mobilenet_tune`, `mobilenet_vartune`), `runs/gemma.tar.gz` (`tune`, `tune_nonprivate`) |
| Appendix G, staleness and equal speeds (non-private EMNIST at server momentum 0.9, 0.5 and 0) | `launchers/overnight_20261130.sh` stage 1a (`run_reference_baselines.py --server-momentum`) | `scripts/analysis/overnight_20261130.py` | `runs/overnight-20261130.tar.gz` (`emnist_momentum_*`) |
| Appendix I and Table 13 (ablations, held-out seeds 19–23) | `v2_queue.sh` (`floor43`, `floor107`, `heldout`), the count and anytrust runs above | `v2_tables.py`, `emnist_extra_tables.py` | `runs/emnist.tar.gz` |
| Appendix J and Fig. 5 (sweeps over ε, q and n) | `launchers/launch_ablations.sh`, `launch_ablations_nK.sh` (`run_ablation_sweeps.py`) | `analyze_ablation_sweeps.py DIR... --json OUT`, then `plot_ablation_sweeps.py --summary OUT --out FIG` | `runs/ablations.tar.gz`, `summaries/ablations/summary.json` |
| Appendix J, population size (MobileNet at n = 5000, K = 1000: 74.67–74.71% for every arm, 32.2% of clients over the cap under population calibration) | `launchers/overnight_20261130.sh` stage 3 (`run_mobilenet_regret.py --n-clients 5000 --buffer-size 1000`) | `scripts/analysis/overnight_20261130.py` | `runs/overnight-20261130.tar.gz` (`mobilenet_n5000`) |
| Appendix K, LaZer proof cost (seconds per input at toy parameters) | `scripts/runners/run_lwr_lazer.sh` (`scripts/benchmarks/benchmark_lwr_lazer.py`) and `native/lazer_demo/` with the patches in `native/lazer_demo/patches/` | — | `summaries/lazer/` |

## Provenance notes

- Each run records `source_sha256`, a hash over the Python package as it stood
  on the machine that produced it. The package here keeps only the modules the
  paper uses, so these hashes cannot be recomputed from this tree. The EMNIST
  runs at ε = 10 of the sweep reproduce `v2-core` exactly, and the shipped
  scripts reproduce the shipped printouts.
- Table 11 prints the first measurement (Oct 29). `summaries/cost/final-20261116/`
  repeats every cost measurement on the code in this repository (its
  `source_sha256.txt` matches `native/pace/src` and `tests`), with voting views:
  every Table 10 column agrees to within 3%, upload sizes and member ingress
  are identical, and every networked release succeeds on its first vote.
  Fig. 4 and the network figures in the paper come from this final run.
- The runs of 30 Nov 2026 (`overnight-20261130`) were compacted in the same
  way. Their netbench used this tree without the re-acknowledgement fix in
  `src/protocol/member.rs`, made the same evening after TLC found the issue: a
  member that is already final now resends its stored commit vote instead of
  signing a new one, in any view. Honest releases never send that request, so
  the fix does not change the measured costs; `tests/views.rs` covers it.
- `requirement_necessity.py` rewrites its JSON; with a different
  `dp_accounting` version the values can differ beyond the tenth decimal place.
