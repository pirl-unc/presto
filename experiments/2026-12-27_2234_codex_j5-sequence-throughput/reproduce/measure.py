"""Measure the model only. The remote worker receives two allowlisted Python archives."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


def measure(config, archives, smoke=False):
    import gc
    import importlib
    import random
    import statistics
    import time

    import torch

    start = time.monotonic()
    torch.set_num_threads(1)
    cuda = bool(config["gpu"]) and not smoke
    device = "cuda" if cuda else "cpu"
    root = tempfile.TemporaryDirectory()
    for name, archive in archives.items():
        with tarfile.open(fileobj=io.BytesIO(archive)) as files:
            files.extractall(Path(root.name) / name, filter="data")
    sys.path.insert(0, root.name)

    def build(package, registers, large=False):
        model = importlib.import_module(package + ".models.presto_v8")
        torch.manual_seed(config["seed"])
        cfg = model.PrestoV8Config(
            q0_arch="sliding_softpocket_fixed",
            register_presentation=registers,
            use_dual_processing=True,
            openness_gated_pres_ctx=True,
            unified_register_priors=True,
            register_free_energy_mode="occupancy_weighted_pocket_energy",
            boltzmann_kd_residual_bound=0.0,
            anchor_pinned_bulge=True,
            thermodynamic_half_life_anchor=True,
            half_life_kinetic_residual_bound=0.45,
            dedicated_ms_encoder=True,
            distinct_binding_assay_heads=True,
            pres_wt_delta_bound=2.0,
            pres_wt_delta_bound_open=1.0,
            dropout=0.0,
            **({"bio_encoder_size": "large"} if large else {}),
        )
        return model.PrestoV8(cfg).to(device)

    def synthetic(package, n):
        data = importlib.import_module(package + ".data.modular")
        rng = random.Random(config["seed"])

        def tokens(length):
            return "".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=length))

        bags = [
            tuple(
                data.MHCInput(
                    mhc_class=cls,
                    groove1=tokens(88),
                    groove2=tokens(91),
                    grooves_on_same_chain=cls == "I",
                )
                for _ in range(2)
            )
            for cls in ("I", "II")
        ]
        return [
            data.Observation(
                observation_id=str(i),
                source="synthetic",
                endpoint="elution_observation",
                value=float(i % 7 == 0),
                peptide=tokens(15 if i % 2 else 9),
                mhc=bags[i % 2][: 2 if (i // 2) % 4 == 0 else 1],
            )
            for i in range(n)
        ]

    def forward(model, rows, surface=False):
        result = model.forward_batch(
            rows, compute_receptors=False, receptors=(), surface_only=surface
        )
        return result["row_log_n_surface" if surface else "primary_mu"]

    def parity(registers):
        baseline = build("reference", registers).eval()
        changed = build("presto", registers).eval()
        changed.load_state_dict(baseline.state_dict(), strict=True)

        def probe(package, model):
            rows = synthetic(package, 16)
            scores = forward(model, rows)
            scores.float().mean().backward()
            with torch.inference_mode():
                surface = forward(model, rows, True)
                return torch.cat((scores.detach(), surface)).cpu()

        old = probe("reference", baseline)
        new = probe("presto", changed)
        torch.testing.assert_close(old, new, atol=1e-5, rtol=1e-5)
        params = dict(changed.named_parameters())
        max_grad = 0.0
        count = 0
        for name, p in baseline.named_parameters():
            grad = params[name].grad
            if p.grad is None and grad is None:
                continue
            torch.testing.assert_close(
                p.grad, grad, atol=1e-5, rtol=1e-5, msg=lambda err, name=name: f"{name} {err}"
            )
            max_grad = max(max_grad, float((p.grad - grad).abs().max()))
            count += 1
        return dict(
            registers=registers,
            scores_max_abs=float((old - new).abs().max()),
            gradients_max_abs=max_grad,
            gradient_tensors=count,
        )

    results = dict(
        torch=str(torch.__version__), parity=[parity(r) for r in (False, True)], cells=[]
    )
    if smoke:
        model = build("presto", True, True)
        forward(model, synthetic("presto", 8)).mean().backward()
        return results
    if cuda:
        results.update(
            gpu=torch.cuda.get_device_name(),
            memory_bytes=torch.cuda.get_device_properties(0).total_memory,
            cuda=torch.version.cuda,
        )
        print("GPU", results, flush=True)
        if "H100" not in results["gpu"]:
            raise RuntimeError("Single H100 required")

    else:
        import platform

        results.update(cpu=platform.machine(), threads=torch.get_num_threads())

    def make_step(package, registers, large, mode, n):
        model = build(package, registers, large)
        rows = synthetic(package, n)
        labels = torch.tensor([r.value for r in rows], device=device)
        peptides = [r.peptide for r in rows]
        if mode == "surface":
            model.eval()

        def step():
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
                if mode == "surface":
                    with torch.inference_mode():
                        return forward(model, rows, True)
                if mode == "ms_encoder":
                    loss = model._encode_ms_peptides(peptides).float().square().mean()
                else:
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        forward(model, rows).reshape(-1), labels
                    )
            loss.backward()
            return loss.detach()

        return model, step

    def paired_cpu(registers):
        n = config["elution_rows"][0]
        runners = {name: make_step(name, registers, False, "elution", n)[1] for name in archives}
        for i in range(-config["warmup"], config["repeats"]):
            runs = {}
            for package in list(runners) if i % 2 == 0 else list(reversed(runners)):
                t = time.perf_counter()
                c = time.process_time()
                value = runners[package]()
                runs[package] = dict(
                    process_ms=round((time.process_time() - c) * 1000, 3),
                    wall_ms=round((time.perf_counter() - t) * 1000, 3),
                )
                if not torch.isfinite(value).item():
                    raise ValueError("Nonfinite measurement")
            if i >= 0:
                results["cells"].append(dict(registers=registers, pair=i, **runs))

    if config.get("paired"):
        for registers in (False, True):
            paired_cpu(registers)
        results["elapsed_s"] = round(time.monotonic() - start, 3)
        return results

    def bench(package, registers, large, mode, n):
        model, step = make_step(package, registers, large, mode, n)
        for _ in range(config["warmup"]):
            step()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(config["repeats"]):
            t = time.perf_counter()
            value = step()
            if cuda:
                torch.cuda.synchronize()
            samples.append(round((time.perf_counter() - t) * 1000, 3))
            if not torch.isfinite(value).all().item():
                raise ValueError("Nonfinite measurement")
        return dict(
            times_ms=samples,
            median_ms=statistics.median(samples),
            peak_alloc_bytes=torch.cuda.max_memory_allocated() if cuda else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else None,
            params=sum(p.numel() for p in model.parameters()),
            ms_params=sum(p.numel() for p in model.ms_backbone.parameters()),
        )

    def run_cell(package, registers, large, mode, n):
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        cell = dict(package=package, registers=registers, large=large, mode=mode, rows=n)
        if time.monotonic() - start > config["stop_new_cells_after_seconds"]:
            cell["skip"] = "time budget"
        else:
            try:
                cell.update(bench(package, registers, large, mode, n))
            except torch.cuda.OutOfMemoryError:
                cell["skip"] = "OOM"
            except Exception as err:
                cell["error"] = repr(err)[:500]
        results["cells"].append(cell)
        print(cell, flush=True)

    for package in archives:
        run_cell(package, False, False, "ms_encoder", config["ms_rows"])
    for n in config["elution_rows"]:
        for mode in ("elution", "surface"):
            for registers in (False, True):
                for package in archives:
                    run_cell(package, registers, False, mode, n)
            run_cell("presto", False, True, mode, n)
            run_cell("presto", True, True, mode, n)
    results["elapsed_s"] = round(time.monotonic() - start, 3)
    return results


def snapshot(commit):
    paths = subprocess.check_output(
        [
            "git",
            "ls-tree",
            "-r",
            "--name-only",
            commit,
            "--",
            "__init__.py",
            "data",
            "models",
            "training",
        ],
        text=True,
    )
    names = [s for s in paths.splitlines() if s.endswith(".py")]
    return subprocess.check_output(["git", "archive", "--format=tar.gz", commit, "--", *names])


def main():
    import os

    here = Path(__file__).resolve().parent
    os.chdir(here.parents[2])
    config = json.loads((here / "launch.json").read_text())
    archives = {name: snapshot(commit) for name, commit in config["models"].items()}
    if sys.argv[1:] == ["--smoke"]:
        print(measure(config, archives, smoke=True))
        return
    if sys.argv[1:] in (["--cpu"], ["--paired"], ["--paired128"]):
        key = sys.argv[1][2:]
        config.update(config[key + "_overrides"])
        results = measure(config, archives)
        results["config"] = config
        output = here.parent / "results" / (key + ".json")
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(results, indent=2) + "\n")
        return
    if sys.argv[1:] != ["--modal"]:
        raise SystemExit("Use --cpu, --paired, --paired128, --smoke or --modal")
    import modal

    app = modal.App("presto-j5-synthetic-throughput")
    image = modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime").pip_install(
        "numpy",
        "pyarrow",
        "orjson",
        "pyyaml",
        "mhcgnomes>=3.107.2",
        "mhcseqs>=2.63.0",
        "scipy",
        "scikit-learn",
        "tqdm",
        "psutil",
        "pandas",
    )
    profile = app.function(
        image=image,
        gpu=config["gpu"],
        max_containers=1,
        timeout=480,
        retries=0,
        cpu=2.0,
        memory=12288,
        scaledown_window=2,
        # Ship the standalone profiler as source across Python 3.12 and 3.11.
        serialized=False,
    )(measure)
    with modal.enable_output(), app.run():
        print("App", app.app_id, flush=True)
        results = profile.remote(config, archives)
        results["app_id"] = app.app_id
    results["config"] = config
    output = here.parent / "results" / "summary.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
