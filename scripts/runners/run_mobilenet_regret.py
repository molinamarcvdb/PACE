"""Count-transfer regret: fixed planned counts vs ledger recalibration,
fine-tuning an ImageNet-pretrained MobileNetV3-Small.

Question: if a fixed count must be chosen before the trace is seen, how much
accuracy does it lose against ledger recalibration with frozen constants?

Arms (caps enforced, committee noise, accountant v2):
  fixedN   fixed noise for N planned charges, N in COUNTS (40 = 2TK/n default)
  recal    committee_capacity with the paper's frozen constants (capacity_public)
  recal2   recal, re-solved from scratch every 10 releases (sigma may also fall)
  plateau  recal2 + plateau rule: when the server-side validation slope of
           the released EMA model drops below --plateau-gain per release,
           halve the planned horizon (>= 10 left), lowering noise and letting
           clients retire past it
  nonprivate  reference: no noise, caps not enforced (not a DP mechanism)
  popcal   population calibration: noise for TK/n = 20 charges, caps not checked
  nocheck40  PACE's default noise (40 charges), caps not checked (isolates retirement)
  localdp  caps enforced; each client noises its own upload at the per-client
           scale, so the aggregate carries K times the reference variance

Conditions: three speed regimes x {no departures, 30% leave at release 50,
30% leave at release 25}, plus severe disparity with 30% joining at 50.
Selection (pilot, and which count is "tuned on the default condition") uses
validation accuracy; the regret table reports test accuracy.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from asyncddp.policy_suitability import (ACCOUNTANTS, PolicyStudyConfig, assignment_order, audit_policy_study,
                                         run_policy_study)
from asyncddp.reference_training import DeviceClientRunner, DeviceEvaluator
from asyncddp.mobilenet_finetune import MobileNetTail, load_cifar10_split
from run_policy_suitability import loader_class_counts, make_trace
from run_policy_characterization import reference_deadline

SPEEDS = {"equal": 0., "moderate": .75, "severe": 1.5}
CHANGES = {"": {}, "leave50": {"departures": {"fraction": .3, "release": 50}},
           "leave25": {"departures": {"fraction": .3, "release": 25}},
           "join50": {"arrivals": {"fraction": .3, "release": 50}}}
CONDITIONS = [f"{s}_{c}" if c else s for c in ("", "leave50", "leave25") for s in SPEEDS] + ["severe_join50"]
DEFAULT_CONDITION = "severe"
COUNTS = (12, 15, 17, 20, 23, 25, 28, 32, 36, 40)
BASELINES = ("nonprivate", "popcal", "nocheck40", "localdp")  # stable conditions only
# Every member honest and online: the committee adds m/h_min times the target variance while the
# charges stay those of the target (m = 8, d_p = 1, so h_min = 6).
HONEST_RATIO = 4. / 3.
HONEST = ("fixed40h", "recalh")
# Any-trust reference: m servers that each add the full noise, so the sum carries m times the
# target variance (m = 2 or 3) while the charges stay those of the target.
ANYTRUST = {"fixed40x2": 2., "fixed40x3": 3., "recalx2": 2., "recalx3": 3.}
# Device-side count accounted with PLD: the same count and charges, with the noise PLD needs for
# that count at delta 7.9e-6. For 20, 28 and 40 charges this is 0.8798, 0.8794 and 0.8778 of the
# fixed-order filter's variance; 0.88 is at least the PLD noise for all three.
PLD_RATIO = 0.88
PLD_COUNTS = tuple(f"fixed{n}p" for n in (20, 28, 40))
ARMS = (tuple(f"fixed{n}" for n in COUNTS) + ("recal", "recal2", "plateau") + BASELINES + HONEST
        + tuple(ANYTRUST) + PLD_COUNTS)
RECAL = {"start_planned_charges": 40, "warmup_releases": 10, "margin": 1.1, "inactivity_factor": 1.}
REPLAN_EVERY = 10
PLATEAU = {"window": 10, "shrink": .5, "min_left": 10}
SEEDS = (14, 15, 16, 17, 18)


def cfg_gain(spec):
    return spec["plateau_gain"]


def options_for(spec, cfg):
    speed, _, change = spec["condition"].partition("_")
    options = dict(json.loads(json.dumps(CHANGES[change])))
    arm = spec["arm"]
    honest = arm in HONEST
    pld = arm in PLD_COUNTS
    ratio = HONEST_RATIO if honest else PLD_RATIO if pld else ANYTRUST.get(arm)
    if honest or pld:
        arm = arm[:-1]
    elif ratio is not None:
        arm = arm[:-2]
    if arm in ("recal", "recal2", "plateau"):
        policy = dict(RECAL)
        if arm != "recal":
            policy["replan_every"] = REPLAN_EVERY
        if arm == "plateau":
            policy["plateau"] = dict(PLATEAU, gain=cfg_gain(spec))
        options.update(arm="committee_capacity", capacity_policy=policy)
    elif arm == "nonprivate":
        options.update(arm="client_fixed_mean", fixed_planned_charges=min(cfg.horizon, 40),
                       fixed_noise_location="committee", enforce_caps=False, noise_free=True)
    elif arm in ("popcal", "nocheck40"):
        options.update(arm="client_fixed_mean", fixed_planned_charges=min(cfg.horizon, 20 if arm == "popcal" else 40),
                       fixed_noise_location="committee", enforce_caps=False)
    elif arm == "localdp":
        options.update(arm="client_fixed_mean", fixed_planned_charges=min(cfg.horizon, 40),
                       fixed_noise_location="client", noise_variance_inflation=float(cfg.buffer_size))
    else:
        options.update(arm="client_fixed_mean", fixed_planned_charges=min(cfg.horizon, int(arm[5:])),
                       fixed_noise_location="committee")
    if ratio is not None:
        options["noise_variance_inflation"] = ratio
    if pld:
        options["pld_fixed_count"] = True
    return speed, options


_SPLITS = {}


def split_for(args):
    key = (args.dataset, args.cut, args.n_clients)
    if key not in _SPLITS:
        _SPLITS.clear()
        if args.dataset == "cifar10":
            _SPLITS[key] = load_cifar10_split(args.data_dir, args.cut, n_clients=args.n_clients,
                                              batch_size=args.batch_size)
        elif args.dataset == "sent140":
            from asyncddp.federated_sent140 import load_sent140_split
            _SPLITS[key] = load_sent140_split(args.data_dir, args.gemma_cache_dir, args.gemma_cut,
                                              batch_size=args.batch_size)
        else:
            from asyncddp.federated_inaturalist import load_inat_split
            _SPLITS[key] = load_inat_split(args.inat_image_dir, args.inat_csv, args.data_dir, args.cut,
                                           task=args.inat_task, top_k=args.top_k,
                                           batch_size=args.batch_size, device=args.feature_device)
    return _SPLITS[key]


class TestScoring:
    """Validation as usual; every EMA evaluation (second call per release) also scores test.

    With every > 1, only releases that are multiples of ``every`` or among the last ``last``
    of the horizon are evaluated; the others are recorded as NaN (not evaluated), never as a
    stale value. Evaluation never feeds training, so the schedule changes no other field."""

    def __init__(self, base, test, horizon=100, every=1, last=10, raw=True):
        self.base, self.test, self.calls, self.ema_test = base, test, 0, []
        self.horizon, self.every, self.last, self.raw = horizon, every, last, raw

    def due(self, release):
        return self.every == 1 or release % self.every == 0 or release > self.horizon - self.last

    def __call__(self, model, loader):
        release = self.calls // 2 + 1
        self.calls += 1
        if not self.due(release) or (not self.raw and self.calls % 2 == 1):
            # raw=False: the first call of a release (the raw, non-EMA model) is not evaluated
            if self.calls % 2 == 0:
                self.ema_test.append(float("nan"))
            return float("nan"), float("nan"), np.array([])
        result = self.base(model, loader)
        if self.calls % 2 == 0:
            with torch.random.fork_rng(devices=[]):
                self.ema_test.append(self.base(model, self.test)[0])
        return result


def slim(payload, cap):
    eps = np.asarray(payload["per_client_reference_epsilon"])
    keep = ("release", "time", "sigma_over_C", "accuracy", "ema_accuracy", "ema_test_accuracy",
            "retired_count", "mean_rdp_budget_fraction", "max_reference_epsilon")
    return {"releases": [{k: r[k] for k in keep if k in r} for r in payload["releases"]],
            "successful_releases": payload["successful_releases"], "stop_reason": payload["stop_reason"],
            "fixed_sigma_over_C": payload["fixed_sigma_over_C"], "capacity_changes": payload["capacity_changes"],
            "capacity_plateaus": payload.get("capacity_plateaus"),
            "model_dimension": payload["model_dimension"],
            "max_epsilon": float(eps.max()), "over_cap_fraction": float((eps > cap + 1e-9).mean()),
            "mean_budget_fraction": float(np.mean(payload["per_client_rdp_spent"]) / payload["rdp_limit"]),
            "jobs_completed": payload["jobs_completed"]}


def run_one(args, spec):
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")  # TF32 matmuls in the fp32 Gemma tail
    path = args.output_dir / f"{spec['condition']}__{spec['arm']}__seed{spec['seed']}.json"
    if path.exists():
        return path, "skip"
    cfg = replace(PolicyStudyConfig(seed=spec["seed"]), clip_norm=args.clip, local_lr=args.lr,
                  num_classes=10 if args.schedule_only else split_for(args).num_classes,
                  server_momentum=args.momentum, n_clients=args.n_clients,
                  buffer_size=args.buffer_size, **ACCOUNTANTS["v2"])
    if args.horizon:
        cfg = replace(cfg, horizon=args.horizon)
    speed, options = options_for(spec, cfg)
    for key in ("departures", "arrivals"):
        if key in options and args.horizon:  # smoke tests: keep the change inside the short horizon
            options[key]["release"] = max(1, options[key]["release"] * cfg.horizon // 100)
    if args.horizon and "capacity_policy" in options:
        options["capacity_policy"]["warmup_releases"] = min(10, cfg.horizon // 4)
        options["capacity_policy"]["start_planned_charges"] = min(40, cfg.horizon)
        if "replan_every" in options["capacity_policy"]:
            options["capacity_policy"]["replan_every"] = max(1, cfg.horizon // 10)
        if "plateau" in options["capacity_policy"]:
            options["capacity_policy"]["plateau"].update(
                window=max(2, cfg.horizon // 10), min_left=max(1, cfg.horizon // 10))
    trace = make_trace(spec["seed"], SPEEDS[speed], cfg)
    started = time.perf_counter()
    extra, metadata = {}, {}
    if args.schedule_only:
        loaders, validation = [None] * cfg.n_clients, None
    else:
        split = split_for(args)
        # The validator wants >= 10 class columns (EMNIST digits); zero columns change nothing for
        # the independent assignment, and CIFAR-10 already has ten.
        order = assignment_order(loader_class_counts(split.loaders, max(10, split.num_classes)), trace.latency_rates,
                                 "independent", cfg.seed)
        loaders, validation = [split.loaders[int(i)] for i in order], split.validation
        torch.manual_seed(cfg.seed)  # same initial head for every arm of a seed
        evaluator = TestScoring(DeviceEvaluator(args.device), split.test, cfg.horizon, args.eval_every,
                                args.eval_last, raw=not args.ema_only)
        if args.dataset == "sent140":
            from asyncddp.gemma_tail import GemmaTail
            model = GemmaTail(args.gemma_cache_dir / f"gemma4e2b_tail_cut{args.gemma_cut}.pt", split.num_classes,
                              rank=args.lora_rank)
        else:
            model = MobileNetTail(args.cut, split.num_classes)
        extra = dict(model=model, ema_decay=.9, client_runner=DeviceClientRunner(args.device), evaluator=evaluator)
        metadata = split.metadata
    payload = run_policy_study(cfg, loaders=loaders, validation=validation, trace=trace,
                               schedule_only=args.schedule_only, **options, **extra)
    if not args.schedule_only:
        if len(extra["evaluator"].ema_test) != len(payload["releases"]):
            raise AssertionError("one test score per release expected")
        for row, accuracy in zip(payload["releases"], extra["evaluator"].ema_test):
            row["ema_test_accuracy"] = accuracy
    # Recompute charges, share variances, one-use upload IDs and work
    # conservation from the full record before it is slimmed.
    audit = audit_policy_study(payload)
    if not audit["passed"]:
        raise AssertionError(f"audit failed for {path.name}")
    out = dict(spec=spec, config=asdict(cfg), options=options, data=metadata,
               comparison_deadline=reference_deadline(cfg, trace),
               runtime_seconds=time.perf_counter() - started, schedule_only=args.schedule_only,
               audit=audit, final_model_sha256=payload["final_model_sha256"],
               per_client_charges=payload["per_client_charges"],
               **slim(payload, cfg.epsilon))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.replace(path)
    return path, f"{out['runtime_seconds']:.0f}s"


def worker(argv_args, spec):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return run_one(argv_args, spec)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "cifar10")
    p.add_argument("--conditions", type=lambda t: t.split(","), default=CONDITIONS)
    p.add_argument("--arms", type=lambda t: t.split(","), default=list(ARMS))
    p.add_argument("--seeds", type=lambda t: [int(x) for x in t.split(",")], default=list(SEEDS))
    p.add_argument("--dataset", choices=("cifar10", "inat", "sent140"), default="cifar10")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--gemma-cache-dir", type=Path, help="sent140: directory with the Gemma cache and tail file")
    p.add_argument("--gemma-cut", type=int, default=33)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=1, help="evaluate every Nth release (plus the last ones)")
    p.add_argument("--eval-last", type=int, default=10, help="with --eval-every > 1: always evaluate the last N")
    p.add_argument("--ema-only", action="store_true", help="evaluate only the EMA model (the reported one)")
    p.add_argument("--inat-image-dir", type=Path, help="iNat-2017 train_val_images tree")
    p.add_argument("--inat-csv", type=Path, help="User-120k federated training CSV")
    p.add_argument("--inat-task", choices=("supercategory", "topK"), default="supercategory")
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--feature-device", default="cpu", help="device for the one-off feature extraction")
    p.add_argument("--cut", type=int, default=12)
    p.add_argument("--clip", type=float, default=.5)
    p.add_argument("--lr", type=float, default=.1)
    p.add_argument("--momentum", type=float, default=.9)
    p.add_argument("--n-clients", type=int, default=1000, help="population size (default 1000)")
    p.add_argument("--buffer-size", type=int, default=200, help="buffer size K (default 200)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--horizon", type=int, default=0, help="smoke tests only")
    p.add_argument("--plateau-gain", type=float, default=5e-4,
                   help="validation-accuracy gain per release below which the plan is shortened")
    p.add_argument("--schedule-only", action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    bad = [c for c in args.conditions if c not in CONDITIONS] + [a for a in args.arms if a not in ARMS]
    if bad:
        p.error(f"unknown names: {bad}")
    if args.dataset == "inat" and not args.schedule_only and not (args.inat_image_dir and args.inat_csv):
        p.error("--dataset inat needs --inat-image-dir and --inat-csv")
    if args.dataset == "sent140" and not args.schedule_only and not args.gemma_cache_dir:
        p.error("--dataset sent140 needs --gemma-cache-dir (and --data-dir with the Sentiment140 CSV)")
    if args.dataset == "inat" and args.data_dir == ROOT / "data" / "cifar10":
        args.data_dir = ROOT / "data" / "inaturalist"
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "inat" and not args.schedule_only:
        split_for(args)  # extract features once before workers fork
    grid = [dict(condition=c, arm=a, seed=s, **({"plateau_gain": args.plateau_gain} if a == "plateau" else {}))
            for c in args.conditions for a in args.arms for s in args.seeds
            if not (a in BASELINES and "_" in c)]
    manifest = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (args.output_dir / "manifest.json").write_text(json.dumps(
        {"args": manifest, "recal": RECAL, "replan_every": REPLAN_EVERY, "plateau": PLATEAU, "counts": COUNTS, "grid_size": len(grid),
         "question": __doc__.splitlines()[0]}, indent=1))
    print(f"{len(grid)} runs", flush=True)
    if args.jobs == 1:
        for spec in grid:
            print(spec, *run_one(args, spec), flush=True)
        return
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(worker, args, spec): spec for spec in grid}
        for done, future in enumerate(as_completed(futures), 1):
            path, note = future.result()
            print(f"[{done}/{len(grid)}] {path.name} {note}", flush=True)


if __name__ == "__main__":
    main()
