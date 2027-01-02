#!/bin/bash
set -euo pipefail
umask 077
mkdir -p /opt/presto-run
cd /opt/presto-run

arm="__ARM__"
bucket="__BUCKET__"
run_prefix="__RUN_PREFIX__"
inputs_uri="__INPUTS_URI__"
eval_assets_uri="__EVAL_ASSETS_URI__"
bundle_digest="__BUNDLE_DIGEST__"
inputs_digest="__INPUTS_DIGEST__"
eval_assets_digest="__EVAL_ASSETS_DIGEST__"
deps_digest="9b313b3269d1a0104f34ad8025ae7a3fc2f016b31047e001d501138a61c6ea53"

exec >>/var/log/presto-job.log 2>&1
export HOME=/root
export PYTORCH_KERNEL_CACHE_PATH="$PWD/kernel-cache"
export CUDA_CACHE_PATH="$PWD/cuda-cache"
export PRESTO_POOL_CACHE_DIR="$PWD/pool-cache"
export PRESTO_EXP_ARM="$arm"
mkdir -p "$PYTORCH_KERNEL_CACHE_PATH" "$CUDA_CACHE_PATH" "$PRESTO_POOL_CACHE_DIR"
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False

sync_log() {
    tail -c 200000 /var/log/presto-job.log > latest.log || true
    gcloud storage cp --quiet latest.log "$run_prefix/arms/$arm/latest.log" >/dev/null 2>&1 || true
    for traj in output/*/val_trajectory.jsonl; do
        if [[ -s "$traj" ]]; then
            gcloud storage cp --quiet "$traj" "$run_prefix/arms/$arm/val_trajectory.jsonl" >/dev/null 2>&1 || true
        fi
    done
    for tel in output/*/telemetry.jsonl; do
        if [[ -s "$tel" ]]; then
            gcloud storage cp --quiet "$tel" "$run_prefix/arms/$arm/telemetry.jsonl" >/dev/null 2>&1 || true
        fi
    done
}

finish() {
    code=$?
    trap - EXIT
    set +e
    echo "[wave-m2:$arm] Worker exit $code at $(date -u)"
    sync_log
    gcloud storage cp --quiet /var/log/presto-job.log "$run_prefix/arms/$arm/attempt-$(hostname).log"
    systemctl poweroff --no-block
    exit "$code"
}
trap finish EXIT

echo "[wave-m2:$arm] Starting $(hostname) at $(date -u)"
(while sleep 45; do sync_log; done) &

gcloud storage cp "$run_prefix/shared/package.tar.gz" .
echo "$bundle_digest  package.tar.gz" | sha256sum -c -
tar -xzf package.tar.gz

gcloud storage cp "$inputs_uri" inputs.tar
echo "$inputs_digest  inputs.tar" | sha256sum -c -
tar -xf inputs.tar
rm -f inputs.tar

gcloud storage cp "$eval_assets_uri" eval_assets.tar.gz
echo "$eval_assets_digest  eval_assets.tar.gz" | sha256sum -c -
tar -xzf eval_assets.tar.gz
rm -f eval_assets.tar.gz

latest_snap=$(gcloud storage ls "$run_prefix/arms/$arm/snapshots/step-*.tar" 2>/dev/null | sort | tail -1 || true)
if [[ -n "$latest_snap" ]]; then
    echo "[wave-m2:$arm] Found prior snapshot $latest_snap -> resuming"
    gcloud storage cp "$latest_snap" resume.tar
fi

for attempt in $(seq 1 60); do
    if nvidia-smi; then break; fi
    sleep 10
done
nvidia-smi

gcloud storage cp "$bucket/shared/toolchain/deps.tar" .
echo "$deps_digest  deps.tar" | sha256sum -c -
tar -xf deps.tar
rm -f deps.tar

/usr/bin/python3 -m venv --without-pip --system-site-packages /opt/presto-env
py=/opt/presto-env/bin/python
export PATH="/opt/presto-env/bin:$PATH" MHCSEQS_DATA="$PWD/catalog" PIP_NO_INDEX=1
"$py" -m pip install --disable-pip-version-check --no-index --find-links "$PWD/wheels" \
    pyarrow pyyaml orjson mhcseqs==2.63.1 mhcgnomes==3.107.2 scipy pandas scikit-learn tqdm psutil
"$py" -c 'import torch, mhcseqs; print(torch.__version__, mhcseqs.default_data_dir()); assert torch.cuda.is_available()'
sync_log

export PRESTO_GPU=H100 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

gcloud storage cp "$bucket/shared/toolchain/python-headers.deb" .
echo "f5924a06298ae0689128498276d3a555e02615a4ecfa8f4417d679a097586f35  python-headers.deb" | sha256sum -c -
dpkg-deb -x python-headers.deb /opt/presto-headers
export CPATH="/opt/presto-headers/usr/include/python3.12:/opt/presto-headers/usr/include:/opt/presto-headers/usr/include/x86_64-linux-gnu/python3.12"

gcloud storage cp "$bucket/shared/toolchain/cpp-tools.tar" .
echo "5834601c14e317b4352e4c0d3928e6ac1c87068bf8c60ef9179216ae646c9373  cpp-tools.tar" | sha256sum -c -
mkdir -p cpp-tools /opt/presto-cxx
tar -xf cpp-tools.tar -C cpp-tools
(cd cpp-tools && sha256sum -c checksums)
for deb in cpp-tools/*.deb; do dpkg-deb -x "$deb" /opt/presto-cxx; done
rm -rf cpp-tools cpp-tools.tar

gcloud storage cp "$bucket/shared/toolchain/openmp.deb" .
echo "cc2ca1193d2c11d7383bdb03dd333cc621d128237b82dafeb8d7f2bd8302f3dd  openmp.deb" | sha256sum -c -
dpkg-deb -x openmp.deb /opt/presto-cxx
rm -f openmp.deb python-headers.deb

cxxroot=/opt/presto-cxx/usr
export CXX="$cxxroot/bin/x86_64-linux-gnu-g++-13"
ln -sfn x86_64-linux-gnu-g++-13 "$cxxroot/bin/g++"
export PATH="$cxxroot/bin:$PATH"
export CPLUS_INCLUDE_PATH="$cxxroot/include/c++/13:$cxxroot/include/x86_64-linux-gnu/c++/13:$cxxroot/include/c++/13/backward"
export LIBRARY_PATH="$cxxroot/lib/gcc/x86_64-linux-gnu/13:$cxxroot/lib/x86_64-linux-gnu:/usr/lib/gcc/x86_64-linux-gnu/13"

"$py" -u - <<'CHECK'
import torch
import torch._inductor.config
if hasattr(torch._inductor.config.triton, "coalesce_tiling_analysis"):
    torch._inductor.config.triton.coalesce_tiling_analysis = False
def tiny(x):
    return (x.sin() * x).float().sum()
cpu = torch.randn((128, 64), requires_grad=True)
t_cpu = torch.compile(tiny, fullgraph=True)(cpu)
t_cpu.backward()
assert torch.isfinite(t_cpu) and cpu.grad is not None and torch.isfinite(cpu.grad).all()
x = torch.ones((256, 256), dtype=torch.bfloat16, device="cuda", requires_grad=True)
loss = torch.compile(tiny, fullgraph=True)(x)
loss.backward()
assert torch.isfinite(loss) and x.grad is not None and torch.isfinite(x.grad).all()
torch.backends.cuda.enable_cudnn_sdp(False)
q, k, v = [torch.randn(16, 8, 16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
assert "FlashAttention" in type(out.grad_fn).__name__
print("Preflight PASSED (Inductor CPU + Triton CUDA + FlashAttention BF16)", torch.__version__, torch.cuda.get_device_name())
CHECK
sync_log

"$py" -u -c '
import runpy, torch
torch.backends.cuda.enable_cudnn_sdp(False)
runpy.run_path("worker.py", run_name="__main__")
'
