"""End-to-end tests for Hitlist temperature, pH, thermal-ramp contrast, and unit-QC ingestion."""

from __future__ import annotations

import pyarrow as pa
import torch

from presto.data.arrow_pool import _ColumnarArrowRowStore
from presto.data.biological_context import extract_sample_biology_by_id
from presto.data.biology_sequences import offline_context_signature
from presto.data.corpus_loader import build_apc_contrast_pool_from_contrasts
from presto.data.hitlist_normalizer import ContrastCurationPolicy
from presto.data.modular import Context, MHCInput, Observation
from presto.data.ms_intensity_pairs import WithinSampleMSItem
from presto.models.presto_v8 import ContinuousAssayModulator, PrestoV8, PrestoV8Config
from presto.training.indirect_ms_intensity import _ms_item_to_observation
from presto.training.v8_helpers import QUANT_CONTRAST_KEY, is_unit_suspect_stability_row
from presto.training.train_v8 import compute_v8_apc_contrast_loss

_H2_DB = MHCInput(
    groove1=(
        "GPHSMRYFETAVSRPGLEEPRYISVGYVDNKEFVRFDSDAENPRYEPRAPWMEQEGPEYWERETQKAKGQEQWFRVSLRNLLGYYNQSAG"
    ),
    groove2=(
        "GSHTLQQMSGCDLGSDWRLLRGYLQFAYEGRDYIALNEDLKTWTAADMAAQITRRKWEQSGAAEHYKAYLEGECVEWLHRYLKNGNATLLR"
    ),
    mhc_class="I",
    grooves_on_same_chain=True,
    species1="mouse",
    species2="mouse",
)
_H2_KB = MHCInput(
    groove1=(
        "GPHSLRYFVTAVSRPGLGEPRYMEVGYVDDTEFVRFDSDAENPRYEPRARWMEQEGPEYWERETQKAKGNEQSFRVDLRTLLGYYNQSKG"
    ),
    groove2=(
        "GSHTIQVISGCEVGSDGRLLRGYQQYAYDGCDYIALNEDLKTWTAADMAALITKHKWEQAGEAERLRAYLEGTCVEWLRRYLKNGNATLLR"
    ),
    mhc_class="I",
    grooves_on_same_chain=True,
    species1="mouse",
    species2="mouse",
)


def test_offline_signature_and_sample_biology_isolate_non37_temperatures() -> None:
    # Explicit 37 C and untagged physiological default have identical offline signatures
    assert offline_context_signature(preparation={"temperature_c": 37.0}) == (
        offline_context_signature(preparation={})
    )
    assert offline_context_signature(preparation={"ph": 7.4}) == offline_context_signature(
        preparation={}
    )
    # Non-37 C (65 C melt or 26 C kinetics) and acidic pH (5.2) are strictly distinct
    assert offline_context_signature(preparation={"temperature_c": 65.0}) != (
        offline_context_signature(preparation={"temperature_c": 37.0})
    )
    assert offline_context_signature(preparation={"temperature_c": 26.0}) != (
        offline_context_signature(preparation={})
    )
    assert offline_context_signature(preparation={"ph": 5.2}) != offline_context_signature(
        preparation={"ph": 7.4}
    )

    samples = pa.table(
        {
            "sample_id": [1, 2, 3],
            "sample_key": ["dc24_37c", "dc24_untagged", "dc24_65c"],
            "dataset_id": ["pxd057919", "pxd057919", "pxd057919"],
            "temperature_c": [37.0, None, 65.0],
            "ph": [7.4, None, 7.4],
            "incubation_time_min": [None, None, None],
        }
    )
    bio_by_s, sig_by_s = extract_sample_biology_by_id(samples)
    # 37 C and untagged match; 65 C NEVER collides with 37 C in ms_intensity_pairs!
    assert sig_by_s[1] == sig_by_s[2]
    assert sig_by_s[3] != sig_by_s[1]
    assert bio_by_s[3]["preparation"] == {"temperature_c": 65.0, "ph": 7.4}
    assert bio_by_s[3]["preparation_units"] == {"temperature_c": "C", "ph": "pH"}

    # WithinSampleMSItem -> Observation preserves preparation temperature_c
    item = WithinSampleMSItem(
        peptide="SIINFEKL",
        sample_id=3,
        study_id="pmid:43223375",
        dataset_id="pxd057919",
        intensity_unit="precursor_quantity",
        detected=True,
        log10_intensity=5.2,
        lod_log10=3.0,
        lod_basis="run_min",
        rank_gauss=0.4,
        mhc_inputs=(_H2_DB, _H2_KB),
        preparation=dict(bio_by_s[3]["preparation"]),
        preparation_units=dict(bio_by_s[3]["preparation_units"]),
    )
    obs = _ms_item_to_observation(item, "ms_item_3")
    assert ContinuousAssayModulator.extract_temperature_c(obs.context) == 65.0


def test_hitlist_paired_thermal_ramp_ingests_and_trains_end_to_end() -> None:
    # Synthetic Hitlist v2 paired_comparisons table modeling PXD057919 (55 C exact + 73 C dropout)
    tbl = pa.table(
        {
            "contrast_id": ["c_55", "c_73_drop"],
            "peptide": ["SIINFEKL", "ASNENMETM"],
            "mhc_ids": [[1, 2], [1, 2]],
            "arm_b_mhc_ids": [[1, 2], [1, 2]],
            "split": ["train", "train"],
            "dataset_id": ["pxd057919_dc24_thermostab", "pxd057919_dc24_thermostab"],
            "study_id": ["pmid:43223375", "pmid:43223375"],
            "contrast_type": ["thermal_ramp", "thermal_ramp"],
            "condition_a": ["dc24_55c", "dc24_73c"],
            "condition_b": ["dc24_37c", "dc24_37c"],
            "perturbation_target": ["temperature", "temperature"],
            "perturbation_mode": ["none", "thermal_ramp"],
            "delta_value": [-1.2, -1.0],
            "delta_unit": ["log2_fc", "presence_delta"],
            "value_a": [400.0, 0.0],
            "value_b": [920.0, 850.0],
            "active_machinery": ["", ""],
            "absent_machinery": ["", ""],
            "arm_b_active_machinery": ["", ""],
            "arm_b_absent_machinery": ["", ""],
            "cytokines": ["", ""],
            "arm_b_cytokines": ["", ""],
            "incubation_time_min": [None, None],
            "arm_b_incubation_time_min": [None, None],
            "temperature_c": [55.0, 73.0],
            "arm_b_temperature_c": [37.0, 37.0],
            "ph": [None, None],
            "arm_b_ph": [None, None],
        }
    )
    pool = build_apc_contrast_pool_from_contrasts(
        tbl,
        mhc_by_id={1: _H2_DB, 2: _H2_KB},
        mhc_tuple=(_H2_DB, _H2_KB),
        id_to_slot={1: 0, 2: 1},
        split="train",
    )
    assert pool is not None and len(pool) == 2
    rows = [pool[0], pool[1]]
    assert rows[0].context.preparation == {"temperature_c": 55.0}
    assert rows[0].context.preparation_units == {"temperature_c": "C"}
    q0 = rows[0].provenance[QUANT_CONTRAST_KEY]
    q1 = rows[1].provenance[QUANT_CONTRAST_KEY]
    assert q0["calibration_mode"] == "thermal_melt_survival"
    assert q0["fc_censor_status"] == "exact"
    assert q0["control_preparation"] == {"temperature_c": 37.0}
    assert q0["control_preparation_units"] == {"temperature_c": "C"}
    assert q1["calibration_mode"] == "thermal_melt_survival"
    assert q1["fc_censor_status"] == "left_censored_loss"
    assert q1["control_preparation"] == {"temperature_c": 37.0}

    # Verify policy directly marks thermal contrasts non-relative (no plex-centering)
    cur = ContrastCurationPolicy().curate(
        perturbation_target="temperature",
        perturbation_mode="thermal_ramp",
        delta_value=-2.0,
        delta_unit="log2_fc",
        dataset_id="pxd057919",
        contrast_type="thermal_ramp",
        has_mhc=True,
    )
    assert cur is not None and cur.calibration_mode == "thermal_melt_survival"

    # End-to-end training step flows gradients into Td50<->half_life<->Kd and melt width!
    torch.manual_seed(5)
    model = PrestoV8(
        PrestoV8Config(
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            dropout=0.0,
            q0_arch="sliding_softpocket_fixed",
            groove_grid_mode="binding_groove",
            distinct_binding_assay_heads=True,
            thermodynamic_half_life_anchor=True,
            thermodynamic_thermal_anchor=True,
            presentation_binding_model="langmuir_occupancy",
            bag_agg_mode="logsumexp",
        )
    )
    loss, _ = compute_v8_apc_contrast_loss(model, rows)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert model.td50_hl_slope_raw is not None and model.td50_hl_slope_raw.grad is not None
    assert float(model.td50_hl_slope_raw.grad.abs()) > 0.0


def test_unit_suspect_stability_row_catches_kon_and_arrow_pool_preserves_qc_and_pep() -> None:
    # Matches real Hitlist v18 sample_id=7024 (pmid:21257290) rate-scale conflict on k_on & k_off
    for ep in ("half_life", "koff", "kon", "tm", "td50"):
        bad = Observation(
            observation_id=f"bad_{ep}",
            source="iedb",
            endpoint=ep,
            peptide="SIINFEKL",
            mhc=(_H2_KB,),
            value=704.0,
            context=Context(preparation={"temperature_c": 37.0}),
            provenance={"unit_review_status": "unit_suspect_rate_scale_conflict"},
        )
        assert is_unit_suspect_stability_row(bad), f"Failed to flag unit_suspect on {ep}"

    # Verify _ColumnarArrowRowStore preserves unit_review_status, pep, q_value, and temperature_c
    raw_tbl = pa.table(
        {
            "peptide": ["SIINFEKL"],
            "endpoint": ["k_on"],
            "value": [704.0],
            "unit": ["nM^-1s^-1"],
            "qualifier": ["="],
            "split": ["train"],
            "dataset_id": ["iedb"],
            "study_id": ["pmid:21257290"],
            "sample_id": [7024],
            "mhc_ids": [[2]],
            "temperature_c": [37.0],
            "unit_review_status": ["unit_suspect_rate_scale_conflict"],
            "pep": [0.002],
            "q_value": [0.005],
        }
    )
    store = _ColumnarArrowRowStore(raw_tbl, mhc_id_to_slot={2: 0})
    obs_d = store.get_dict(0)
    assert obs_d["context"]["preparation"] == {"temperature_c": 37.0}
    assert obs_d["provenance"]["unit_review_status"] == "unit_suspect_rate_scale_conflict"
    assert obs_d["provenance"]["pep"] == 0.002
    assert obs_d["provenance"]["q_value"] == 0.005
