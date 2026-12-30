"""Preview the original quantitative decks alone on CPU. Never build the entire release."""

import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from presto.data import hitlist_v2_loader as v2
from presto.data.arrow_pool import build_quant_allele_diff_sampler
from presto.data.corpus_loader import load_protected_embargo_sidecar


def decks(directory):
    read = v2._read_v2_fact

    def only_affinity(rel, method_name, **kwargs):
        if method_name == "pmhc_assays":
            return read(rel, method_name, **kwargs)
        return None

    rel = v2._open_v2_release(directory)
    lookup, objs, ids = v2._load_v2_mhc_catalog(rel.mhc)
    ctx = SimpleNamespace(
        rel=rel,
        manifest=rel.manifest,
        mhc_by_id=lookup,
        mhc_tuple=objs,
        id_to_slot=ids,
        samples_table=rel.samples,
        pmap_idx={},
    )
    with (
        patch.object(v2, "_read_v2_fact", only_affinity),
        patch.object(type(rel), "mhc_ms_peptides", return_value=None),
    ):
        data = v2.load_hitlist_v2_release(
            directory,
            shared_ctx=ctx,
            protected=load_protected_embargo_sidecar(
                directory / "protected_embargo_peptides.json.gz"
            ),
            policy=v2.HitlistV2LoadPolicy(load_bulk_ms=False, load_contrasts=False),
        )
    for cls in (1, 2):
        pool = data.streams[f"class{cls}_quantitative_affinity"]
        s = build_quant_allele_diff_sampler(
            pool,
            quant_endpoints=frozenset(("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")),
            cyclic=True,
            seed=643 + cls,
        )
        print(cls, len(pool), s.counts, flush=True)
        yield s


if __name__ == "__main__":
    for cls, s in enumerate(decks(Path(sys.argv[1])), 1):
        size = cls * 48
        draws = []
        rng = random.Random(42)
        for step in range(500):
            batch = s.sample(rng, size)
            if step % 4 == 0:
                draws.append(batch)
        with open(Path(sys.argv[2]) / f"deck-{cls}.pkl", "wb") as f:
            pickle.dump(draws, f)
        a, b = draws[0][0]
        print(a.observation_id, a.endpoint, a.assay_method, a.provenance, b.provenance)
