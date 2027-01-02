"""Validate the shipped runner with archived *training* method counts, no evaluation labels."""

import inspect
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
from presto.data.arrow_pool import _ColumnarArrowRowStore
from presto.data.assay_measurement import AssayMethod
from presto.data.biology_sequences import require_training_catalog
from presto.models.presto_v8 import resolve_binding_output_head, resolve_stability_output_head
from presto.scripts import runplz_presto_v6 as runner
from presto.training.ligand_epoch import LigandEpoch

root = Path(__file__).resolve().parent
config = json.loads((root / "launch.json").read_text())
args = config["training_args"]
inspect.signature(runner.run_presto_v6).bind(**args)
if runner.resolve_v6_model_config(args["size_preset"])["d_model"] != 256:
    raise RuntimeError("Incorrect G1 width")
epoch = LigandEpoch(
    tuple(config["eligible"]), args["exact_ligand_batch_size"], args["seed"], root / "unused.jsonl"
)
assert epoch.steps == args["steps"] and epoch.cursor(epoch.steps) == tuple(config["eligible"])
store = _ColumnarArrowRowStore(pa.table({}))
routes = Counter()
detectors = Counter()
records = json.loads((root / "descriptors.json").read_text())
for row in records:
    raw = {k: v for k, v in row.items() if k.startswith("assay_")}
    ep = row["endpoint"]
    unit = {"qualitative_binding": "binary", "tm": "degC", "t_half": "min"}.get(ep, "nM")
    stub = dict(
        endpoint=ep,
        split="train",
        mhc_ids=[1],
        peptide="AAAAAAAAA",
        qualifier="=",
        value=1.0,
        unit=unit,
        **raw,
    )
    obs = store._row_to_obs_dict(0, stub)
    method = AssayMethod(**(obs.get("assay_method") or {}))
    expected = {"radiometric": "radioactivity"}.get(raw["assay_detector"], raw["assay_detector"])
    if method.detector != expected:
        raise ValueError((raw, method))
    endpoint = obs["endpoint"]
    readout = (
        resolve_stability_output_head
        if endpoint in ("tm", "half_life")
        else resolve_binding_output_head
    )
    head = readout(endpoint, method)
    routes[ep + "/" + head] += row["n"]
    detectors[method.detector] += row["n"]
assert routes["ic50/ic50_fluor_purified"] >= 12737 and routes["t_half/half_life_fluor"] == 4157
result = dict(
    apc_segments=require_training_catalog(),
    plan=epoch.plan,
    steps=epoch.steps,
    primary_rows=epoch.cursor(epoch.steps),
    descriptor_groups=len(records),
    routes=routes,
    detectors=detectors,
    split="train",
    test_accessed=False,
)
print(json.dumps(result, indent=2))
(root / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
