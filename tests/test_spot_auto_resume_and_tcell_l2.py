"""Unit tests for Spot `--auto-resume` resolution/round-trip and `tcell_proto_emb` L2 fix."""

from __future__ import annotations

from importlib import util as importlib_util
from pathlib import Path
import random

import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.v8_helpers import EMA
from presto.training.train_v8 import train_step_v8


def _load_runplz_v6():
    p = Path("scripts/runplz_presto_v6.py").resolve()
    spec = importlib_util.spec_from_file_location("runplz_presto_v6_testmod", p)
    assert spec is not None and spec.loader is not None
    mod = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resolve_auto_resume_checkpoint_modes(tmp_path: Path) -> None:
    mod = _load_runplz_v6()
    resolve = mod.resolve_auto_resume_checkpoint

    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    local_last = out_dir / "last.pt"
    local_last.write_bytes(b"ckpt-local")

    # 1. Explicit resume_from always takes precedence
    eff, ckpt_p, did = resolve(
        out_dir=out_dir,
        vol_out_prefix="exp/run1",
        resume_from="explicit/path.pt",
        auto_resume=True,
    )
    assert eff == "explicit/path.pt" and ckpt_p is None and did is False

    # 2. auto_resume=False ignores existing local last.pt
    eff, ckpt_p, did = resolve(
        out_dir=out_dir,
        vol_out_prefix="exp/run1",
        auto_resume=False,
    )
    assert eff == "" and ckpt_p is None and did is False

    # 3. auto_resume=True picks local last.pt first without calling remote fetch
    called: list[str] = []

    def _never_fetch(rel: str) -> Path:
        called.append(rel)
        raise AssertionError("Should prefer local last.pt")

    eff, ckpt_p, did = resolve(
        out_dir=out_dir,
        vol_out_prefix="exp/run1",
        fetch_fn=_never_fetch,
        auto_resume=True,
    )
    assert eff == str(local_last) and ckpt_p == local_last and did is True and called == []

    # 4. Fresh Spot VM (no local last.pt) pulls from remote volume via fetch_fn
    local_last.unlink()
    remote_pulled = tmp_path / "staged_last.pt"
    remote_pulled.write_bytes(b"ckpt-remote")

    def _ok_fetch(rel: str) -> Path:
        called.append(rel)
        return remote_pulled

    eff, ckpt_p, did = resolve(
        out_dir=out_dir,
        vol_out_prefix="exp/run1",
        fetch_fn=_ok_fetch,
        auto_resume=True,
    )
    assert called == ["exp/run1/last.pt"]
    assert eff == str(remote_pulled) and ckpt_p == remote_pulled and did is True

    # 5. Remote 404 / FileNotFoundError falls back cleanly to fresh start
    def _missing_fetch(_rel: str) -> Path:
        raise FileNotFoundError("not on volume yet")

    eff, ckpt_p, did = resolve(
        out_dir=out_dir,
        vol_out_prefix="exp/run1",
        fetch_fn=_missing_fetch,
        auto_resume=True,
    )
    assert eff == "" and ckpt_p is None and did is False


def test_auto_resume_checkpoint_full_state_roundtrip(tmp_path: Path) -> None:
    mod = _load_runplz_v6()
    cfg = PrestoV8Config.from_flat(d_model=32, n_layers=1, n_heads=2, d_ff=64)
    m1 = PrestoV8(cfg)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    rng1 = random.Random(123)
    _ = rng1.random()
    ema1 = EMA(m1, decay=0.99)
    with torch.no_grad():
        for p in m1.parameters():
            p.add_(0.05)
    ema1.update(m1)

    ckpt_path = tmp_path / "last.pt"
    mod.save_v6_checkpoint(
        ckpt_path,
        step=750,
        run_id="spot_run__abc123",
        run_name="spot_run",
        size_preset="S",
        model_config={"d_model": 32},
        model=m1,
        optimizer=opt1,
        famo=None,
        rng=rng1,
        val_history=[
            {"step": 250, "m6": 70.1},
            {"step": 500, "m6": 78.4},
            {"step": 750, "m6": 83.2},
        ],
        ema=ema1,
    )

    # Fresh VM resolves via auto-resume and restores exact step, weights, EMA, val_history & RNG
    eff, found_p, did = mod.resolve_auto_resume_checkpoint(
        out_dir=tmp_path,
        vol_out_prefix="exp/spot_run__abc123",
        auto_resume=True,
    )
    assert did is True and found_p == ckpt_path and eff == str(ckpt_path)

    m2 = PrestoV8(cfg)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    ema2 = EMA(m2, decay=0.99)
    rng2 = random.Random(999)
    step, val_hist, prev_rid = mod.restore_v6_checkpoint(
        Path(eff),
        model=m2,
        optimizer=opt2,
        famo=None,
        rng=rng2,
        device=torch.device("cpu"),
        ema=ema2,
    )
    assert step == 750
    assert prev_rid == "spot_run__abc123"
    assert len(val_hist) == 3 and val_hist[-1]["step"] == 750
    assert ema2.updates == ema1.updates
    assert rng2.random() == rng1.random()
    for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items(), strict=True):
        assert k1 == k2 and torch.allclose(v1, v2)


def test_tcell_mod_l2_regularizes_tcell_proto_emb() -> None:
    cfg = PrestoV8Config.from_flat(
        d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0, groove_topology_dropout_p=0.0
    )
    model_l2 = PrestoV8(cfg)
    model_no = PrestoV8(cfg)
    model_no.load_state_dict(model_l2.state_dict())
    # Seed non-zero weights into tcell_proto_emb while keeping exogenous_emb at 0
    for m in (model_l2, model_no):
        with torch.no_grad():
            m.output_types.exogenous_emb.zero_()
            for p in m.output_types.tcell_proto_emb.parameters():
                p.fill_(0.5)
    mhc = MHCInput(
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR",
        mhc_class="I",
    )
    obs = [
        Observation(
            observation_id="tc1",
            source="unit",
            endpoint="tcell_response",
            peptide="NLVPMVATV",
            mhc=(mhc,),
            context=Context(delivery="peptide", apc_context="pbmc"),
            value=1.0,
            unit="binary",
        )
    ]
    opt_l2 = torch.optim.SGD(model_l2.parameters(), lr=0.1)
    opt_no = torch.optim.SGD(model_no.parameters(), lr=0.1)
    metrics = train_step_v8(model_l2, opt_l2, obs, tcell_mod_l2_weight=0.2)
    train_step_v8(model_no, opt_no, obs, tcell_mod_l2_weight=0.0)
    norm_l2 = float(
        sum(p.pow(2).sum().item() for p in model_l2.output_types.tcell_proto_emb.parameters())
    )
    norm_no = float(
        sum(p.pow(2).sum().item() for p in model_no.output_types.tcell_proto_emb.parameters())
    )
    assert metrics["loss_tcell_mod_l2"] > 0.1
    assert norm_l2 < norm_no
