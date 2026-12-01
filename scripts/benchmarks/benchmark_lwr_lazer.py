#!/usr/bin/env python3
"""Measure actual OPALWR + native seed proofs through the committee gates.

Client proofs are generated before the post-upload timer. Every worker
verifies the client and noise proofs itself. This is a functional prototype
benchmark, not a certified 128-bit parameter set or a DP-sampling proof.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from asyncddp.prototype import ClientSigner, LWRBackend, LWRCodec, LWRMaskGenerator, PrivatiserCommittee
from asyncddp.prototype.crypto import sign
from asyncddp.prototype.opalwr_seed_proof import NativeSeedProofConfig, SeedProofSpec
from asyncddp.prototype.opalwr_share_binding import ShareCommitmentKey
from asyncddp.prototype.protocol import ReleaseAborted
from native.lazer_demo import seed_sharing as native


def prepare_one(args):
    signer, values, setup, collection, setup_key = args
    started = time.perf_counter()
    upload = signer.prepare_lwr_upload(values, setup=setup, collection=collection,
                                       trusted_setup_verification_key=setup_key,
                                       model_version=0, model_digest=hashlib.sha256(b"lwr-lazer-benchmark-model").digest())
    return upload, 1000 * (time.perf_counter() - started)


def prepare_profiles(args):
    for m in args.committee_sizes:
        folder = args.profiles / f"m{m}"
        folder.mkdir(parents=True, exist_ok=True)
        spec_path = folder / "spec.json"
        if spec_path.exists():
            spec = SeedProofSpec.from_data(json.loads(spec_path.read_text()))
            if (spec.seed_modulus, spec.seed_dimension, spec.committee_size, spec.threshold) != (
                args.seed_modulus, args.seed_dimension, m, 2 * m // 3 + 1):
                raise ValueError("existing spec differs from requested parameters")
        else:
            spec = SeedProofSpec(args.seed_modulus, args.seed_dimension, 2 * m // 3 + 1, m,
                                 ShareCommitmentKey.generate(args.seed_modulus, args.seed_dimension + 1))
            spec_path.write_text(json.dumps(spec.public_data(), indent=2) + "\n")
        report = native.describe_profile(spec)
        print(f"m={m}: {report['rows']} rows, {report['binary_columns']} columns, "
              f"relation modulus {report['proof_modulus'].bit_length()} bits", flush=True)
        parameters = folder / "parameters"
        if not parameters.exists():
            native.arithmetic.prepare_binary_profile(args.lazer_root, parameters,
                native.compile_seed_sharing(native.profile_statement(spec)), report,
                native.parameter_filename(spec), args.sage, args.timeout)
        native.arithmetic.check_binary_profile(parameters, report, native.parameter_filename(spec))
        config = NativeSeedProofConfig(spec, str(args.lazer_root.resolve()), str(parameters.resolve()),
                                      hashlib.sha256((parameters / "profile.json").read_bytes()).hexdigest())
        (folder / "config.json").write_text(json.dumps(config.public_data(), indent=2) + "\n")


def run_configuration(args, m, clients, dimension):
    config = NativeSeedProofConfig.from_data(json.loads((args.profiles / f"m{m}" / "config.json").read_text()))
    q, k = config.spec.seed_modulus, config.spec.seed_dimension
    max_inputs = max(args.clients) + m
    application_modulus, padding = 65537, 8
    masked_modulus = max_inputs * padding * application_modulus
    if masked_modulus >= q:
        raise ValueError("seed modulus must exceed encoded application modulus")
    # Record the sampled public matrix; private seeds, padding and proof
    # randomness remain OS-backed. This is not setup certification.
    generator = LWRMaskGenerator.sample_public_matrix(seed_modulus=q, mask_modulus=masked_modulus,
                                                      seed_dimension=k, output_dimension=dimension)
    backend = LWRBackend(generator, LWRCodec(application_modulus, masked_modulus, max_inputs, padding), config)
    signers = tuple(ClientSigner.generate(i) for i in range(clients))
    rows = []
    control = {}
    with PrivatiserCommittee(m, lwr_backend=backend, max_charges=1,
                             certified_sampling_probability=1.0, certified_noise_std=args.noise_std,
                             client_verification_keys={s.client_id: s.verification_key for s in signers},
                             native_proof_slots=args.native_proof_slots,
                             timeout_s=args.timeout) as committee:
        for repetition in range(-args.warmups, args.repetitions):
            committee.reset()
            collection = committee.open_lwr_collection(0)
            setup = committee.lwr_client_setup()
            started = time.perf_counter()
            jobs = [(s, ((s.client_id % 3) - 1,) * dimension, setup, collection,
                     committee.setup_verification_key) for s in signers]
            with ProcessPoolExecutor(max_workers=args.client_workers, mp_context=mp.get_context("spawn")) as pool:
                prepared = list(pool.map(prepare_one, jobs))
            client_wall = 1000 * (time.perf_counter() - started)
            uploads = tuple(row[0] for row in prepared)
            client_times = [row[1] for row in prepared]
            if args.smoke and repetition == 0:
                item = uploads[0].protected_input
                if len(uploads) < 2:
                    raise ValueError("the wrong-statement proof control requires two clients")
                # Reuse a well-formed proof for ANOTHER submission. This tests
                # binding without conflating it with the native hostile-byte
                # decoder (whose failure is a separate availability outcome).
                proof = uploads[1].protected_input.seed_proof.proof
                changed = replace(item, seed_proof=replace(item.seed_proof,
                                  proof=proof))
                transport = backend.transport(setup.roster.public_identities, setup.roster.threshold)
                changed = replace(changed, signature=sign(signers[0].signing_key,
                                                          transport.upload_digest(changed)))
                invalid = (replace(uploads[0], protected_input=changed), *uploads[1:])
                try:
                    committee.run_round(prepared_uploads=invalid, round_id=0,
                                        sampling_probability=1.0, noise_std=args.noise_std)
                except ReleaseAborted as error:
                    if "native seed-sharing proof rejected" not in str(error):
                        raise RuntimeError("invalid-proof control failed for another reason") from error
                    control["signed_wrong_statement_proof_rejected_before_charge"] = True
                else:
                    raise RuntimeError("signed invalid proof was admitted")
            print(f"m={m} K={clients} p={dimension}: round {repetition + 1}/{args.repetitions}; "
                  f"client preparation {client_wall/1000:.2f}s", flush=True)
            result = committee.run_round(prepared_uploads=uploads, round_id=0,
                                         sampling_probability=1.0, noise_std=args.noise_std)
            if args.noise_std == 0:
                expected = sum((i % 3) - 1 for i in range(clients))
                if not np.all(result.aggregate == expected):
                    raise RuntimeError("honest aggregate differs from the client sum")
            if result.metrics.backend != "lwr_lazer_seed_proof":
                raise RuntimeError("benchmark silently selected another backend")
            control["honest_release_after_checks"] = True
            row = {"m": m, "clients": clients, "dimension": dimension,
                   "repetition": repetition, "client_workers": args.client_workers,
                   "native_proof_slots": args.native_proof_slots,
                   "client_preparation_wall_ms": client_wall,
                   "client_preparation_p95_ms": float(np.percentile(client_times, 95)),
                   "client_proof_bytes_median": statistics.median(len(u.protected_input.seed_proof.proof) for u in uploads),
                   "client_proofs": clients, "committee_noise_proofs": m,
                   "required_independent_verifications": m * (clients + m),
                   "post_upload_ms": result.metrics.post_upload_ms,
                   "phase_wall_ms": {name: max(values.values()) for name, values in result.phase_arrivals_ms.items()},
                   "metrics": result.metrics.to_dict()}
            if repetition >= 0:
                rows.append(row)
            print(f"  post-upload {row['post_upload_ms']/1000:.3f}s; "
                  f"client proof {row['client_proof_bytes_median']/1024:.1f} KiB", flush=True)
    return {"config": config.public_data(), "public_matrix": generator.matrix,
            "codec": {"M": application_modulus, "P": masked_modulus,
             "padding_range": padding, "max_inputs": max_inputs}, "controls": control, "raw": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--lazer-root", type=Path, default=native.arithmetic.profile.DEFAULT_ROOT)
    parser.add_argument("--sage", default="sage")
    parser.add_argument("--committee-sizes", type=lambda s: tuple(map(int, s.split(','))), default=(4,))
    parser.add_argument("--clients", type=lambda s: tuple(map(int, s.split(','))), default=(2,))
    parser.add_argument("--dimensions", type=lambda s: tuple(map(int, s.split(','))), default=(64,))
    parser.add_argument("--seed-modulus", type=int, default=(1 << 61) - 1)
    parser.add_argument("--seed-dimension", type=int, default=2)
    parser.add_argument("--client-workers", type=int, default=4)
    parser.add_argument("--native-proof-slots", type=int, default=2,
                        help="single-host native concurrency cap; all privatisers still verify independently")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--noise-std", type=float, default=1.324)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.repetitions < 1 or args.warmups < 0 or args.client_workers < 1
            or any(x < 1 for x in (*args.clients, *args.dimensions))):
        parser.error("invalid benchmark counts")
    if args.prepare:
        prepare_profiles(args)
        return
    if args.output is None or args.output.exists():
        parser.error("provide a new --output path")
    results = {"backend": "lwr_lazer_seed_proof", "production_security_claim": False,
               "dp_sampling_proof": False, "python": sys.version, "platform": platform.platform(),
               "warmups": args.warmups, "repetitions": args.repetitions, "configurations": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for m in args.committee_sizes:
        for clients in args.clients:
            for dimension in args.dimensions:
                results["configurations"].append(run_configuration(args, m, clients, dimension))
                args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"JSON: {args.output}", flush=True)


if __name__ == "__main__":
    main()
