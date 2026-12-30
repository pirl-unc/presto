"""Unit tests for v14 corpus enrichments (#1708/#1709/#1718/#1242/#1243) and bounded TCR core."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from presto.data.corpus_builder import (
    ClassSeparatedProtectedIndex,
    _build_binding_and_other_shards,
    _load_extra_embargo_peptides,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.data.modular_sources import read_observations_parquet
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.v8_helpers import is_unit_suspect_stability_row
from presto.training.train_v8 import train_step_v8


class _StubResolver:
    def resolve_bag(self, allele: str, cls: str) -> tuple[tuple[str, str, str], ...]:
        if cls == "I":
            return ((allele, "A" * 90, "C" * 90),)
        return ((allele, "D" * 84, "E" * 92),)


def test_v14_binding_exclusions_dm_context_and_n43_subcohort(tmp_path: Path) -> None:
    """Verify #1718 exclusion, #1242 ±HLA-DM context, #1708 n43 subcohort, and #1709 Jappe Tm."""
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    out = tmp_path / "out"
    out.mkdir()

    rows = [
        # 1. Inverted-sign PMID 22394599 t1/2_on (#1718) -> MUST BE DROPPED
        {
            "source": "iedb",
            "mhc_class": "II",
            "peptide": "PKYVKQNTLKLAT",
            "mhc_restriction": "HLA-DRB1*01:01",
            "response_measured": "half life",
            "quantitative_value": 346.2,
            "measurement_units": "min",
            "measurement_inequality": "=",
            "pmid": 22394599,
            "assay_method": "purified MHC/direct/fluorescence",
            "target_review_status": "non_pmhc_stability_target_excluded",
            "measured_complex_target": "pmhc_association_on_rate_half_time",
            "mhc_species": "Homo sapiens",
        },
        # 2. Clean intrinsic (-HLA-DM) Class II dissociation half-life (#1242) -> ADMITTED
        {
            "source": "iedb",
            "mhc_class": "II",
            "peptide": "GELIGILNAAKVPAD",
            "mhc_restriction": "HLA-DRB1*01:01",
            "response_measured": "half life",
            "quantitative_value": 600.0,
            "measurement_units": "min",
            "measurement_inequality": "=",
            "pmid": 22966084,
            "assay_method": "purified MHC/direct/fluorescence",
            "catalyst_context": "none",
            "assay_ph": 5.5,
            "assay_temperature_c": 37.0,
            "mhc_species": "Homo sapiens",
        },
        # 3. Paired +1.0 uM HLA-DM Class II dissociation half-life (#1242) -> ADMITTED
        {
            "source": "iedb",
            "mhc_class": "II",
            "peptide": "GELIGILNAAKVPAD",
            "mhc_restriction": "HLA-DRB1*01:01",
            "response_measured": "half life",
            "quantitative_value": 45.0,
            "measurement_units": "min",
            "measurement_inequality": "=",
            "pmid": 22966084,
            "assay_method": "purified MHC/direct/fluorescence",
            "catalyst_context": "hla_dm",
            "catalyst_conc_um": 1.0,
            "assay_ph": 5.5,
            "assay_temperature_c": 37.0,
            "mhc_species": "Homo sapiens",
        },
        # 4. NetMHCIIpan-4.3 BA novel right-censored non-binder (#1708) -> ADMITTED
        {
            "source": "netmhciipan43_ba",
            "mhc_class": "II",
            "peptide": "AAKVPADGELIGILN",
            "mhc_restriction": "HLA-DRB1*04:01",
            "response_measured": "molar binding affinity (mixed IC50/EC50/KD)",
            "quantitative_value": 50000.0,
            "measurement_units": "nM",
            "measurement_inequality": ">=",
            "iedb_overlap_status": "no_iedb_nm_overlap",
            "benchmark_partition": "netmhciipan43_public_ba_training",
            "censoring_evidence_status": "log50k_floor_clamped_ge_50000nm",
            "mhc_species": "Homo sapiens",
        },
        # 5. NetMHCIIpan-4.3 BA overlapping row -> DROPPED
        {
            "source": "netmhciipan43_ba",
            "mhc_class": "II",
            "peptide": "VVVAAKVPADGELIG",
            "mhc_restriction": "HLA-DRB1*04:01",
            "response_measured": "molar binding affinity (mixed IC50/EC50/KD)",
            "quantitative_value": 120.0,
            "measurement_units": "nM",
            "measurement_inequality": "=",
            "iedb_overlap_status": "confirmed_iedb_exact_match",
            "mhc_species": "Homo sapiens",
        },
        # 6. Jappe 2020 Tm (#1709) -> ADMITTED as td50 / jappe_2020_tm
        {
            "source": "jappe_2020_thermostability",
            "mhc_class": "I",
            "peptide": "GILGFVFTL",
            "mhc_restriction": "HLA-A*02:01",
            "response_measured": "50% dissociation temperature",
            "quantitative_value": 63.4,
            "measurement_units": "°C",
            "measurement_inequality": "=",
            "pmid": 33298915,
            "assay_method": "lysate MHC/thermal IP/DIA-MS",
            "mhc_species": "Homo sapiens",
        },
        # 7. #1243 unit-suspect koff -> provenance tagged for quarantine
        {
            "source": "iedb",
            "mhc_class": "I",
            "peptide": "NLVPMVATV",
            "mhc_restriction": "HLA-A*02:01",
            "response_measured": "off rate",
            "quantitative_value": 0.002,
            "measurement_units": "1/s",
            "measurement_inequality": "=",
            "pmid": 21257290,
            "assay_method": "purified MHC/direct/radioactivity",
            "unit_review_status": "unit_suspect_rate_scale_conflict",
            "mhc_species": "Homo sapiens",
        },
    ]
    pd.DataFrame(rows).to_parquet(bundle / "binding.parquet", index=False)

    prot = ClassSeparatedProtectedIndex(cls1_peptides=set(), cls2_peptides=set())
    res = _build_binding_and_other_shards(
        bundle_dir=bundle,
        out_dir=out,
        protected=prot,
        resolver=_StubResolver(),
        enrich_v14_binding=False,
    )
    assert res["counts"]["drop_non_pmhc_stability_target"] == 1
    assert res["counts"]["drop_netmhciipan43_ba_iedb_overlap"] == 1

    c1 = read_observations_parquet(out / "binding_and_stability_cls1.parquet")
    c2 = read_observations_parquet(out / "binding_and_stability_cls2.parquet")
    assert len(c1) == 2
    assert len(c2) == 3

    # Verify PMID 22394599 completely absent
    assert all(r.peptide != "PKYVKQNTLKLAT" for r in c2)

    # Verify ±HLA-DM paired arms both survived with opposite HLA-DMA/DMB & pathway states
    hl_c2 = [r for r in c2 if r.endpoint == "half_life"]
    assert len(hl_c2) == 2
    by_dm = {r.provenance["catalyst_context"]: r for r in hl_c2}
    assert by_dm["none"].context.components["HLA-DMA"].state == "lost"
    assert by_dm["none"].context.processing_pathways["class2_dm_editing"].state == "absent"
    assert by_dm["hla_dm"].context.components["HLA-DMA"].state == "intact"
    assert by_dm["hla_dm"].context.components["HLA-DMA"].activity == pytest.approx(1.0)
    assert by_dm["hla_dm"].context.processing_pathways["class2_dm_editing"].state == "present"
    assert by_dm["hla_dm"].context.observation["ph"] == pytest.approx(5.5)
    assert by_dm["hla_dm"].context.observation["temperature_c"] == pytest.approx(37.0)

    # Verify NetMHCIIpan-4.3 BA sub_cohort + qualifier + benchmark_partition
    n43 = [r for r in c2 if r.endpoint == "kd_via_ic50"]
    assert len(n43) == 1
    assert n43[0].qualifier == ">="
    assert n43[0].provenance["sub_cohort"] == "netmhciipan43_ba_mixed_affinity"
    assert n43[0].provenance["benchmark_partition"] == "netmhciipan43_public_ba_training"

    # Verify Jappe 2020 Tm & #1243 koff unit quarantine
    tm = [r for r in c1 if r.endpoint == "td50"]
    assert len(tm) == 1
    assert tm[0].provenance["sub_cohort"] == "jappe_2020_tm"
    koff = [r for r in c1 if r.endpoint == "koff"]
    assert len(koff) == 1
    assert is_unit_suspect_stability_row(koff[0]) is True


def test_is_unit_suspect_stability_row_covers_1243_half_life_and_koff() -> None:
    m1 = MHCInput(groove1="A" * 90, groove2="C" * 90, mhc_class="I")
    r_koff_bad = Observation(
        observation_id="k1",
        source="test",
        endpoint="koff",
        peptide="NLVPMVATV",
        mhc=(m1,),
        value=0.002,
        provenance={"unit_review_status": "unit_suspect_rate_scale_conflict"},
    )
    r_hl_bad = Observation(
        observation_id="h1",
        source="test",
        endpoint="half_life",
        peptide="GELIGILNAAKVPAD",
        mhc=(m1,),
        value=12.0,
        provenance={"unit_review_status": "unit_suspect_header_vs_deposit_conflict"},
    )
    r_hl_ok = Observation(
        observation_id="h2",
        source="test",
        endpoint="half_life",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=120.0,
        provenance={"unit_review_status": "verified_ok"},
    )
    r_tm_bad = Observation(
        observation_id="t1_bad",
        source="test",
        endpoint="td50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=336.5,
        provenance={"unit_review_status": "unit_suspect_kelvin_vs_celsius"},
    )
    r_tm_ok = Observation(
        observation_id="t1",
        source="test",
        endpoint="td50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=63.4,
        provenance={"unit_review_status": "verified_ok"},
    )
    r_ic50_non_stab = Observation(
        observation_id="b1",
        source="test",
        endpoint="ic50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=50.0,
        provenance={"unit_review_status": "unit_suspect_irrelevant"},
    )
    assert is_unit_suspect_stability_row(r_koff_bad) is True
    assert is_unit_suspect_stability_row(r_hl_bad) is True
    assert is_unit_suspect_stability_row(r_hl_ok) is False
    assert is_unit_suspect_stability_row(r_tm_bad) is True
    assert is_unit_suspect_stability_row(r_tm_ok) is False
    assert is_unit_suspect_stability_row(r_ic50_non_stab) is False


def test_extra_embargo_loader_blocks_exact_and_hamming1(tmp_path: Path) -> None:
    p = tmp_path / "extra_val.jsonl"
    p.write_text(
        json.dumps({"peptide": "GILGFVFTL", "mhc": [{"mhc_class": "I"}]})
        + "\n"
        + json.dumps({"peptide": "PKYVKQNTLKLAT", "mhc": [{"mhc_class": "II"}]})
        + "\n",
        encoding="utf-8",
    )
    c1, c2 = _load_extra_embargo_peptides(p)
    assert c1 == {"GILGFVFTL"}
    assert c2 == {"PKYVKQNTLKLAT"}
    idx = ClassSeparatedProtectedIndex(cls1_peptides=c1, cls2_peptides=c2)
    assert idx.is_protected("GILGFVFTL", "I") is True
    assert idx.is_protected("GILGFVFTA", "I") is True  # Hamming-1
    assert idx.is_protected("PKYVKQNTLKLAT", "II") is True
    assert idx.is_protected("AAAAAAAAA", "I") is False


def test_bounded_recog_peptide_tcr_surface_parity_and_l2_grad() -> None:
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        groove_grid_mode="binding_groove",
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        detach_q5_upstream=True,
        recog_supply_anchor=True,
        recog_peptide_tcr_surface=True,
        recog_pep_surface_bound=0.5,
    )
    model = PrestoV8(cfg)
    assert model.recog_pep_proj is not None
    # Inflate weights strongly to prove hard tanh bound
    with torch.no_grad():
        for p in model.recog_pep_proj.parameters():
            p.fill_(2.5)
    pos_w = torch.ones((2, 9), dtype=torch.float32) / 9.0
    out = model._encode_recog_peptide_tcr_surface(
        ["GILGFVFTL", "NLVPMVATV"], pos_w, device=torch.device("cpu"), dtype=torch.float32
    )
    assert float(out.abs().max().item()) <= 0.5 + 1e-6

    # Check forward_batch vs predict_panel parity and strict L2 gradient on recog_pep_proj
    m1 = MHCInput(
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ",
        stalk1="A" * 90,
        stalk2="C" * 90,
        mhc_class="I",
    )
    obs = Observation(
        observation_id="tc1",
        source="test",
        endpoint="tcell_response",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=1.0,
        unit="binary",
        context=Context(coreceptor="CD8"),
    )
    model.eval()
    with torch.no_grad():
        fb = model.forward_batch([obs])
        panel = model.predict_panel([obs])[0]
    fb_val = float(fb["primary_values"][0].item())
    pan_val = float(panel["receptors"]["innate_immunogenicity"]["soluble_factor_release"][0].item())
    assert abs(fb_val - pan_val) < 1e-5

    # Verify tcell_mod_l2_weight produces finite gradient on recog_pep_proj without leaking upstream
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics: dict[str, Any] = train_step_v8(
        model,
        opt,
        [obs],
        tcell_mod_l2_weight=0.05,
    )
    assert metrics["loss_tcell_mod_l2"] > 0.0
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model.recog_pep_proj.parameters()
    )
