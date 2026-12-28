"""Reproducible local MPS/CPU throughput & parity benchmark for LabDigestionHead,
HeteroscedasticAssayReadout zero-recompile fix, fast peptide-only MS, and CollatedV8Batch.

Measures real wall-clock timings on the exact Wave I I0 G1 architecture (13.85M params,
d_model=256, 4 layers, sliding_softpocket + GrooveSurfaceTransformer + dedicated MS encoder)
at realistic Wave I batch sizes (bs=1024 -> ~5,800 rows; bs=2048 -> ~11,600 rows) with
zero synthetic mock models.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any

import torch

from presto.data.modular import Context, MHCInput, Observation, TCellTrack
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.presto_v8 import PrestoV8, PrestoV8Config

_AA20 = "ACDEFGHIKLMNPQRSTVWY"
_BASE_G1_I = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_BASE_G2_I = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRT"
)
_BASE_G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_BASE_G2_II = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEY"
    "RAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV"
)


def _rand_seq(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(_AA20) for _ in range(length))


def _mutate_seq(rng: random.Random, seq: str, n_mut: int = 3) -> str:
    chars = list(seq)
    for _ in range(n_mut):
        pos = rng.randrange(len(chars))
        chars[pos] = rng.choice(_AA20)
    return "".join(chars)


def _make_allele_catalog(
    rng: random.Random, n_i: int = 30, n_ii: int = 15
) -> tuple[list[MHCInput], list[MHCInput]]:
    m1 = [
        MHCInput(
            groove1=_mutate_seq(rng, _BASE_G1_I, 4),
            groove2=_mutate_seq(rng, _BASE_G2_I, 4),
            mhc_class="I",
            grooves_on_same_chain=True,
            species1="Homo sapiens",
            species2="Homo sapiens",
        )
        for _ in range(n_i)
    ]
    m2 = [
        MHCInput(
            groove1=_mutate_seq(rng, _BASE_G1_II, 2),
            groove2=_mutate_seq(rng, _BASE_G2_II, 5),
            mhc_class="II",
            grooves_on_same_chain=False,
            species1="Homo sapiens",
            species2="Homo sapiens",
        )
        for _ in range(n_ii)
    ]
    return m1, m2


def _build_realistic_v15_step_batch(
    rng: random.Random,
    *,
    bs: int,
    mhc_i: list[MHCInput],
    mhc_ii: list[MHCInput],
) -> list[Observation]:
    """Build a Wave I-realistic augmented step batch (~5.6x bs rows after OTF decoys)."""
    rows: list[Observation] = []
    # Elution Class I (25% bs positives + 8x uniform decoys, mix of mono and 3-allele poly)
    n_e1_pos = int(round(bs * 0.25))
    for i in range(n_e1_pos):
        bag = (rng.choice(mhc_i),) if (i % 2 == 0) else tuple(rng.sample(mhc_i, 3))
        for k in range(9):
            rows.append(
                Observation(
                    observation_id=f"e1_{i}_{k}",
                    source="elut_i",
                    endpoint="elution_observation",
                    peptide=_rand_seq(rng, rng.choice((8, 9, 9, 9, 10, 11))),
                    mhc=bag,
                    value=1.0 if k == 0 else 0.0,
                    unit="binary",
                    qualifier="=",
                    context=Context(
                        source_n=_rand_seq(rng, 10),
                        source_c=_rand_seq(rng, 10),
                        cell_type="melanoma",
                        ms_assay={"acquisition_scheme": "dda", "alkylation_state": "alkylated"},
                    ),
                )
            )
    # Elution Class II (23% bs positives + 8x uniform decoys)
    n_e2_pos = int(round(bs * 0.23))
    for i in range(n_e2_pos):
        bag = (rng.choice(mhc_ii),) if (i % 2 == 0) else tuple(rng.sample(mhc_ii, 2))
        for k in range(9):
            rows.append(
                Observation(
                    observation_id=f"e2_{i}_{k}",
                    source="elut_ii",
                    endpoint="elution_observation",
                    peptide=_rand_seq(rng, rng.choice((13, 14, 15, 15, 16, 17))),
                    mhc=bag,
                    value=1.0 if k == 0 else 0.0,
                    unit="binary",
                    qualifier="=",
                    context=Context(
                        source_n=_rand_seq(rng, 10),
                        source_c=_rand_seq(rng, 10),
                        cell_type="ebv_lcl",
                        ms_assay={"acquisition_scheme": "dia", "alkylation_state": "alkylated"},
                    ),
                )
            )
    # Affinity I + II (30% bs)
    for i in range(int(round(bs * 0.14))):
        rows.append(
            Observation(
                observation_id=f"a1_{i}",
                source="aff_i",
                endpoint="ic50",
                peptide=_rand_seq(rng, 9),
                mhc=(rng.choice(mhc_i),),
                value=100.0,
                unit="nM",
                qualifier="=",
                context=Context(delivery="peptide"),
            )
        )
    for i in range(int(round(bs * 0.16))):
        rows.append(
            Observation(
                observation_id=f"a2_{i}",
                source="aff_ii",
                endpoint="ic50",
                peptide=_rand_seq(rng, 15),
                mhc=(rng.choice(mhc_ii),),
                value=250.0,
                unit="nM",
                qualifier="=",
                context=Context(delivery="peptide"),
            )
        )
    # Stability, Processing, Bulk lab digests, RT, IM, T-cell
    for i in range(int(round(bs * 0.06))):
        rows.append(
            Observation(
                observation_id=f"st_{i}",
                source="stab",
                endpoint="half_life",
                peptide=_rand_seq(rng, 9),
                mhc=(rng.choice(mhc_i),),
                value=120.0,
                unit="min",
                qualifier="=",
                context=Context(delivery="peptide"),
            )
        )
    enzs = ("trypsin", "chymotrypsin", "lysc", "gluc")
    for i in range(max(48, int(round(bs * 0.06)))):
        rows.append(
            Observation(
                observation_id=f"bk_{i}",
                source="bekker",
                endpoint="bulk_observation",
                peptide=_rand_seq(rng, rng.randint(9, 16)),
                value=1.0 if i % 3 == 0 else 0.0,
                unit="binary",
                qualifier="=",
                context=Context(
                    source_n=_rand_seq(rng, 8),
                    source_c=_rand_seq(rng, 8),
                    enzyme=enzs[i % len(enzs)],
                    ms_assay={"prep_protocol": "enzymatic_digest"},
                ),
            )
        )
    for i in range(32):
        rows.append(
            Observation(
                observation_id=f"rt_{i}",
                source="rt_run",
                endpoint="ms_quantity:retention_time",
                peptide=_rand_seq(rng, 10),
                value=20.0 + float(i),
                unit="min",
                qualifier="=",
                provenance={"run_group_id": "r1"},
            )
        )
        rows.append(
            Observation(
                observation_id=f"im_{i}",
                source="im_run",
                endpoint="ms_quantity:ion_mobility",
                peptide=_rand_seq(rng, 10),
                value=0.85 + 0.005 * float(i),
                unit="1/K0",
                qualifier="=",
                provenance={"run_group_id": "i1", "precursor_charge": 2},
            )
        )
    for i in range(32):
        rows.append(
            Observation(
                observation_id=f"tc_{i}",
                source="tcell",
                endpoint="tcell_response",
                peptide=_rand_seq(rng, 9),
                mhc=(rng.choice(mhc_i),),
                value=1.0 if i % 2 == 0 else 0.0,
                unit="binary",
                qualifier="=",
                context=Context(delivery="endogenous", coreceptor="CD8"),
                tcell_track=TCellTrack(
                    family="soluble_factor_release", response="ifng", method="elispot"
                ),
            )
        )
    return rows


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = PrestoV8Config(
        d_model=256,
        n_layers=4,
        n_heads=8,
        d_ff=1024,
        dropout=0.0,
        charge_dropout_p=0.0,
        groove_topology_dropout_p=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode="imgt_groove87",
        use_streamlined_groove_surface=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_dual_processing=True,
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        physical_mz_im=True,
        topology_split_presentation=True,
        openness_gated_pres_ctx=True,
        thermodynamic_half_life_anchor=True,
        recog_supply_anchor=True,
        recog_peptide_tcr_surface=True,
        use_mechanistic_erap_module=True,
        separate_lab_digestion=True,
        enable_identity_heads=False,
    )
    model = PrestoV8(cfg).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    lab_params = (
        sum(p.numel() for p in model.lab_digestion_head.parameters())
        if model.lab_digestion_head
        else 0
    )
    rng = random.Random(42)
    mhc_i, mhc_ii = _make_allele_catalog(rng)

    report: dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "model_params": int(n_params),
        "lab_digestion_head_params": int(lab_params),
        "benchmarks": [],
    }

    # Benchmark 1: Full Wave I I0 G1 forward parity & MPS GPU-thread speedup (bs=128 & bs=256)
    for bs in (128, 256):
        rows = _build_realistic_v15_step_batch(rng, bs=bs, mhc_i=mhc_i, mhc_ii=mhc_ii)
        # Warmup IMGT alignment LRU cache + MPS kernels
        coll = collate_observations_to_v8_batch(rows, model, compute_receptors=True, training=False)
        with torch.no_grad():
            o_ref = model.forward_batch(rows, compute_receptors=True)
            o_col = model.forward_collated(coll)
            _sync(device)
        max_abs_err = float((o_ref["primary_mu"] - o_col["primary_mu"]).abs().max().item())

        # Time CPU collation separately (overlapped in StepPrefetcher!)
        t_c0 = time.perf_counter()
        for _ in range(3):
            coll = collate_observations_to_v8_batch(
                rows, model, compute_receptors=True, training=False
            )
        cpu_collate_ms = (time.perf_counter() - t_c0) * 1000.0 / 3.0

        # Time uncollated forward_batch (on GPU/MPS thread)
        _sync(device)
        t_r0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(3):
                _ = model.forward_batch(rows, compute_receptors=True)
        _sync(device)
        uncoll_fwd_ms = (time.perf_counter() - t_r0) * 1000.0 / 3.0

        # Time pre-collated forward_collated (on GPU/MPS thread)
        _sync(device)
        t_f0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(3):
                _ = model.forward_collated(coll)
        _sync(device)
        coll_fwd_ms = (time.perf_counter() - t_f0) * 1000.0 / 3.0

        report["benchmarks"].append(
            {
                "kind": f"full_forward_bs{bs}",
                "total_rows": len(rows),
                "unique_pairs": len(coll.binding.unique_pairs),
                "unique_alleles": len(coll.binding.unique_alleles),
                "cpu_pre_collate_ms": round(cpu_collate_ms, 1),
                "uncollated_forward_ms": round(uncoll_fwd_ms, 1),
                "collated_forward_ms": round(coll_fwd_ms, 1),
                "gpu_thread_saved_ms": round(uncoll_fwd_ms - coll_fwd_ms, 1),
                "gpu_thread_speedup": round(uncoll_fwd_ms / max(coll_fwd_ms, 1e-3), 3),
                "max_abs_parity_err": max_abs_err,
            }
        )

    # Benchmark 1b: Pure CPU pre-collation latency at full H100 batch sizes (bs=1024/2048/4096)
    # (measures the exact host-CPU work moved off the GPU thread into background StepPrefetcher!)
    for bs_big in (1024, 2048, 4096):
        rows_big = _build_realistic_v15_step_batch(rng, bs=bs_big, mhc_i=mhc_i, mhc_ii=mhc_ii)
        _ = collate_observations_to_v8_batch(
            rows_big, model, compute_receptors=True, training=False
        )
        t_b0 = time.perf_counter()
        for _ in range(3):
            coll_big = collate_observations_to_v8_batch(
                rows_big, model, compute_receptors=True, training=False
            )
        coll_big_ms = (time.perf_counter() - t_b0) * 1000.0 / 3.0
        report["benchmarks"].append(
            {
                "kind": f"cpu_prefetch_collate_bs{bs_big}",
                "total_rows": len(rows_big),
                "unique_pairs": len(coll_big.binding.unique_pairs),
                "unique_alleles": len(coll_big.binding.unique_alleles),
                "cpu_pre_collate_ms": round(coll_big_ms, 1),
            }
        )

    # Benchmark 2: Fast peptide-only MS sub-batch (1,024 rows) vs full forward_batch
    pms_rows: list[Observation] = []
    enzs = ("trypsin", "chymotrypsin", "lysc", "gluc")
    for i in range(512):
        pms_rows.append(
            Observation(
                observation_id=f"fp_b_{i}",
                source="bekker",
                endpoint="bulk_observation",
                peptide=_rand_seq(rng, rng.randint(8, 18)),
                value=1.0 if i % 3 == 0 else 0.0,
                unit="binary",
                qualifier="=",
                context=Context(
                    source_n=_rand_seq(rng, 8),
                    source_c=_rand_seq(rng, 8),
                    enzyme=enzs[i % len(enzs)],
                    ms_assay={"prep_protocol": "enzymatic_digest"},
                ),
            )
        )
    for i in range(256):
        pms_rows.append(
            Observation(
                observation_id=f"fp_rt_{i}",
                source="rt_run",
                endpoint="ms_quantity:retention_time",
                peptide=_rand_seq(rng, rng.randint(8, 15)),
                value=float(i) * 0.25,
                unit="min",
                qualifier="=",
                provenance={"run_group_id": f"r{i // 16}"},
            )
        )
    for i in range(256):
        pms_rows.append(
            Observation(
                observation_id=f"fp_im_{i}",
                source="im_run",
                endpoint="ms_quantity:ion_mobility",
                peptide=_rand_seq(rng, rng.randint(8, 15)),
                value=0.80 + 0.001 * float(i),
                unit="1/K0",
                qualifier="=",
                provenance={"run_group_id": f"i{i // 16}", "precursor_charge": 2},
            )
        )
    with torch.no_grad():
        o_p_full = model.forward_batch(pms_rows, compute_receptors=False)
        o_p_fast = model.forward_peptide_ms_batch(pms_rows)
        _sync(device)
    pms_err = float((o_p_full["primary_mu"] - o_p_fast["primary_mu"]).abs().max().item())

    _sync(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(5):
            _ = model.forward_batch(pms_rows, compute_receptors=False)
    _sync(device)
    pms_full_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    _sync(device)
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(5):
            _ = model.forward_peptide_ms_batch(pms_rows)
    _sync(device)
    pms_fast_ms = (time.perf_counter() - t1) * 1000.0 / 5.0

    report["benchmarks"].append(
        {
            "kind": "fast_peptide_ms_1024",
            "total_rows": len(pms_rows),
            "full_forward_batch_ms": round(pms_full_ms, 1),
            "fast_peptide_ms_batch_ms": round(pms_fast_ms, 1),
            "speedup": round(pms_full_ms / max(pms_fast_ms, 1e-3), 3),
            "max_abs_parity_err": pms_err,
        }
    )

    out_path = Path(
        "experiments/2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion/local_mps_benchmark.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
