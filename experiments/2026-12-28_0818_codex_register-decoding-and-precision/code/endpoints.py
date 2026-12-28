"""Post-hoc endpoint diagnostic using both Pairformer role marginals."""

import time
import torch
from evaluate import BANK, OUT, _load_model, get_rows, git, save, digest
from presto.models.register_layout import spans_for_length
from presto.models.binding_interfaces import BINDING_ROLE_NAMES


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rows, meta = get_rows()
    out = dict(
        commit=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        test_accessed=False,
        results={},
    )
    for h in ("G3", "G4"):
        source = BANK / h / "last.pt"
        model = _load_model(source)
        start = time.perf_counter()
        pred = []
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            res = model.forward_batch(batch, compute_receptors=False)
            role = res["q0"]["role_marginals"]
            for row, bc in zip(batch, res["row_best_q0"], strict=True):
                assert bc >= 0
                a = role[res["cand_pair_ids"][bc]].float()
                assert torch.isfinite(a).all()

                def score(span, a=a):
                    s, w = span
                    return float(
                        a[s, BINDING_ROLE_NAMES.index("P1")]
                        * a[s + w - 1, BINDING_ROLE_NAMES.index("P9")]
                    )

                pred.append(max(spans_for_length(len(row.peptide)), key=score))
        result = dict(
            source_sha256=digest(source), seconds=time.perf_counter() - start, predictions=pred
        )
        for label in ("I", "II", "II_excluding_legacy"):
            match = [
                (r, s, w)
                for r, (s, w) in zip(meta, pred, strict=True)
                if r["mhc"] == label.split("_")[0] and ("_" not in label or r["filtered"])
            ]
            result[label] = dict(
                n=len(match),
                exact_start=sum(s == r["start"] for r, s, w in match),
                exact_span=sum(s == r["start"] and w == r["width"] for r, s, w in match),
            )
            print(h, label, result[label])
        out["results"][h] = result
    save(OUT / "endpoints.json", out)


if __name__ == "__main__":
    main()
