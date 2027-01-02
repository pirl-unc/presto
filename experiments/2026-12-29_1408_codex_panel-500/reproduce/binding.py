"""Presto G1 affinity and binary calls with unnecessary nonbinding branches skipped."""

import json
from settings import RESULT
import torch
from presto.models.presto_v8 import PrestoV8, PrestoV8Config


def model():
    return PrestoV8(PrestoV8Config(**json.loads((RESULT / 'g1_config.json').read_text())))


def predict(net, rows):
    unique = {}
    positions = []
    pairs = []
    for row in rows:
        (m,) = row.mhc
        key = (m.groove1, m.groove2, m.stalk1, m.stalk2)
        positions.append(unique.setdefault(key, len(unique)))
        pairs.append((row.peptide, m.groove1, m.groove2, m.grooves_on_same_chain))
    aux = [v for m in unique for v in m[2 if net.groove_surface_encoder is not None else 0 :] if v]
    pooled, states = net._encode_all([r.peptide for r in rows], aux_seqs=aux)
    q = net._encode_binding_pairs(
        pairs, pooled, states, disable_inner_ckpt=True, compute_core_rel_recog=False
    )
    d, _ = net.canonical_kd_from_q0(q)
    if net.groove_surface_encoder is None:
        g1, g2 = [torch.stack([pooled[m[j]] for m in unique]) for j in (0, 1)]
    else:
        surf = net.groove_surface_encoder(
            [(m[0], m[1], None) for m in unique], device=d.device, dtype=d.dtype, top_drop_p=0.0
        )
        g1, g2 = surf['z_g1'], surf['z_g2']
    z = net.mhc_g_proj(torch.cat((g1, g2), dim=-1))
    for j, proj in [(2, net.mhc_s1_proj), (3, net.mhc_s2_proj)]:
        if any(m[j] for m in unique):
            h = torch.stack([pooled[m[j]] if m[j] else z.new_zeros(z.size(-1)) for m in unique])
            z = z + proj(h) * z.new_tensor([bool(m[j]) for m in unique])[:, None]
    op = q.get('pair_open_prob')
    v, lv = net._predict_binding_or_stability_batch(
        [r.endpoint for r in rows],
        q["z_bind"],
        z.index_select(0, torch.tensor(positions, device=d.device)),
        assay_methods=[r.assay_method for r in rows],
        contexts=[r.context for r in rows],
        open_prob=None if op is None else op.detach(),
        boltzmann_fe=q.get("boltzmann_fe"),
        kd_canon_mu=d,
    )
    return v, lv, d
