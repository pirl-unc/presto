"""Check identical aggregate counts after partitioning the live test fixtures."""

from collections import Counter
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import sys
import resource
import time

from presto.data.hitlist_v2_loader import HitlistV2LoadPolicy, load_hitlist_v2_release
from presto.tests.live_ms_release import ms_releases

root = Path(__file__).resolve().parents[1] / "results"


def totals(parts, bulk):
    start = time.monotonic()
    release = Path.home() / ".hitlist/releases" / ("v15" if bulk else "v16")
    pol = HitlistV2LoadPolicy(
        splits=("train" if bulk else "validation",),
        load_bulk_ms=bulk,
        load_contrasts=False,
        verify_integrity=bulk,
    )
    counts = Counter()
    with TemporaryDirectory() as tmp:
        for path in ms_releases(release, Path(tmp), bulk=bulk, parts=parts):
            data = load_hitlist_v2_release(path, policy=pol)
            assert not data.test_accessed
            counts.update({k: len(v) for k, v in data.streams.items()})
            if bulk:
                counts.update(
                    {
                        f"receipt/{key}": value
                        for key, value in data.normalization_receipt[
                            "bulk_ms_protocol_split"
                        ].items()
                    }
                )
            else:
                assert data.normalization_receipt["alkylation_remapped_samples"] == 0
            del data
    return dict(counts=counts, seconds=round(time.monotonic() - start, 2))


if __name__ == "__main__":
    parts = int(sys.argv[1])
    result = {"v15": totals(parts, True), "v16": totals(parts, False)}
    result["peak_rss_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
        2,
    )
    if parts != 1:
        base = json.loads((root / "projection-1.json").read_text())
        for key in ("v15", "v16"):
            assert result[key]["counts"] == base[key]["counts"]
    (root / f"projection-{parts}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(parts, result)
