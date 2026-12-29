"""One exact pass over typed ligand rows, independent of sampler prefetch and retries."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..data.modular import Observation


def ligand_cursor(sizes: tuple[int, int], batch_size: int, step: int) -> tuple[int, int]:
    """Cumulative Class I and II draws shared by projection, sampling and recovery."""
    stop = min(sum(sizes), step * batch_size)
    first = stop * sizes[0] // sum(sizes)
    return first, stop - first


class LigandEpoch:
    """Index batches by the optimizer's 1-based step. Only committed steps advance coverage."""

    def __init__(
        self,
        sizes: tuple[int, int],
        batch_size: int,
        seed: int,
        journal: Path,
        *,
        start_step: int = 0,
        block: int = 64,
    ):
        if min(*sizes, batch_size, block) < 1:
            raise ValueError("Expected two nonempty pools and positive batch and block sizes")
        self.sizes = sizes
        self.batch_size = batch_size
        self.steps = math.ceil(sum(sizes) / batch_size)
        if not 0 <= start_step <= self.steps:
            raise ValueError("Invalid checkpoint step")
        rng = np.random.default_rng(seed)
        self.decks = []
        digest = hashlib.sha256(f"{sizes}/{batch_size}/{seed}/{block}".encode())
        for n in sizes:
            # Preserve some allele locality for the shared hard-mining bank.
            blocks = rng.permutation(math.ceil(n / block))
            perm = (blocks[:, None] * block + np.arange(block)).ravel()
            deck = perm[perm < n]
            digest.update(deck.tobytes())
            self.decks.append(deck)
        self.plan = digest.hexdigest()
        self.journal = journal
        self.completed = 0
        self.counts: Counter[str] = Counter()
        if start_step:
            # Prefetch or a crash may leave the log ahead of the durable optimizer state.
            with journal.open() as fh:
                lines = [fh.readline() for _ in range(start_step)]
            for line in lines:
                record = json.loads(line)
                if record["plan"] != self.plan or record["step"] != self.completed + 1:
                    raise ValueError("Ligand journal does not match checkpoint")
                self.counts.update(record["counts"])
                self.completed += 1
            tmp = journal.with_suffix(".partial")
            tmp.write_text("".join(lines))
            tmp.replace(journal)
        elif journal.exists() and journal.stat().st_size:
            raise ValueError("Existing ligand journal requires a checkpoint or a new run directory")

    def cursor(self, step: int) -> tuple[int, int]:
        return ligand_cursor(self.sizes, self.batch_size, step)

    def indices(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        if not 1 <= step <= self.steps:
            raise IndexError(step)
        a, b = self.cursor(step - 1)
        c, d = self.cursor(step)
        return self.decks[0][a:c], self.decks[1][b:d]

    def verify(
        self, step: int, batch: Sequence[Observation], excluded: frozenset[str]
    ) -> Counter[str]:
        """Check the actual training batch before taking an irreversible optimizer step."""
        if step != self.completed + 1:
            raise ValueError("Out-of-order ligand step")
        n = sum(map(len, self.indices(step)))
        parents = batch[:n]
        if len(parents) != n or any(
            r.endpoint != "elution_observation" or not r.mhc for r in parents
        ):
            raise ValueError("Missing primary typed ligand")
        positives = Counter(
            r.observation_id for r in parents if r.value is not None and r.value >= 0.5
        )
        counts = Counter(primary_positive=positives.total(), primary_other=n - positives.total())
        easy: Counter[str] = Counter()
        same: Counter[str] = Counter()
        hard: Counter[str] = Counter()
        for row in batch[n:]:
            if row.endpoint != "elution_observation":
                continue
            method = row.provenance.get("background_method")
            if method not in {
                "unified_length_proteome",
                "parent_length_proteome",
                "whole_protein_disjoint",
                "hard_mined_proteome",
            }:
                counts["other_elution_rows"] += 1
                continue
            parent = row.provenance["parent_observation_id"]
            if row.value != 0 or row.peptide.replace("I", "L") in excluded:
                raise ValueError("Invalid or excluded ligand decoy")
            counts[method] += 1
            if method == "hard_mined_proteome":
                hard[parent] += 1
            else:
                easy[parent] += 1
                if method == "whole_protein_disjoint":
                    same[parent] += 1
        if (
            easy != {p: 8 * k for p, k in positives.items()}
            or hard != {p: 2 * k for p, k in positives.items()}
            or not same <= hard
        ):
            raise ValueError(
                f"Incomplete per-positive ligand negatives: "
                f"{positives.total()} positives, {easy.total()} regular, {hard.total()} mined"
            )
        counts["same_protein_fallback"] = 2 * positives.total() - same.total()
        return counts

    def commit(self, step: int, counts: Counter[str], seconds: float) -> None:
        if step != self.completed + 1 or step > self.steps:
            raise ValueError("Out-of-order ligand step")
        record = dict(
            step=step,
            plan=self.plan,
            unique=self.cursor(step),
            counts=dict(counts),
            seconds=seconds,
        )
        with self.journal.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        self.counts.update(counts)
        self.completed = step

    def stream_coverage(self) -> dict[str, dict[str, float | int]]:
        """Use committed primary rows, never the unused stratified sampler counters."""
        return {
            name: {
                "pool_rows": total,
                "total_draws": seen,
                "unique_rows_seen": seen,
                "overall_epochs": round(seen / total, 4),
                "unique_coverage_pct": round(100 * seen / total, 2),
            }
            for name, total, seen in zip(
                ("class1_elution_ms", "class2_elution_ms"),
                self.sizes,
                self.cursor(self.completed),
                strict=True,
            )
        }

    def report(self) -> dict[str, Any]:
        return dict(
            steps=self.completed,
            eligible=self.sizes,
            unique=self.cursor(self.completed),
            complete=self.completed == self.steps,
            counts=dict(self.counts),
            plan=self.plan,
        )
