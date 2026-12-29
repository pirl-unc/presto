#!/bin/bash
set -euo pipefail
umask 077
mkdir -p /opt/presto-run
cd /opt/presto-run
bucket=gs://presto-g1-357760984037-20261228-ce8f
exec >>/var/log/presto-job.log 2>&1
export HOME=/root PYTORCH_KERNEL_CACHE_PATH="$PWD/kernel-cache" CUDA_CACHE_PATH="$PWD/cuda-cache"
mkdir -p "$PYTORCH_KERNEL_CACHE_PATH" "$CUDA_CACHE_PATH"
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False
sync_log() {
    tail -c 180000 /var/log/presto-job.log > latest.log
    for journal in output/*/ligand_epoch.jsonl; do
        if [[ -s "$journal" ]]; then
            tail -1 "$journal" >> latest.log
            gcloud storage cp --quiet "$journal" "$bucket/diagnostics/$(hostname)/ligand_epoch.jsonl" >/dev/null 2>&1 || true
        fi
    done
    gcloud storage cp --quiet latest.log "$bucket/latest.log" >/dev/null 2>&1 || true
}
finish() {
    code=$?
    trap - EXIT
    set +e
    echo "Worker exit $code at $(date -u)"
    sync_log
    gcloud storage cp --quiet /var/log/presto-job.log "$bucket/attempt-$(hostname).log"
    systemctl poweroff --no-block
    exit "$code"
}
trap finish EXIT
echo "Starting $(hostname) at $(date -u)"
(while sleep 45; do sync_log; done) &
gcloud storage cp "$bucket/package.tar.gz" .
echo "BUNDLE_DIGEST  package.tar.gz" | sha256sum -c -
tar -xzf package.tar.gz
gcloud storage cp "$bucket/inputs.tar" .
tar -xf inputs.tar
# Never silently start over when a recovery object exists or listing fails.
gcloud storage ls --recursive "$bucket" > objects.txt
resume=$(grep -E '/snapshots/step-[0-9]{5}.tar$' objects.txt | sort | tail -1 || true)
if [[ -n "$resume" ]]; then gcloud storage cp "$resume" resume.tar; fi
for attempt in $(seq 1 60); do if nvidia-smi; then break; fi; sleep 10; done
nvidia-smi
gcloud storage cp "$bucket/deps.tar" .
echo "DEPS_DIGEST  deps.tar" | sha256sum -c -
tar -xf deps.tar
/usr/bin/python3 -m venv --without-pip --system-site-packages /opt/presto-env
py=/opt/presto-env/bin/python
export PATH="/opt/presto-env/bin:$PATH" MHCSEQS_DATA="$PWD/catalog" PIP_NO_INDEX=1
"$py" -m pip install --disable-pip-version-check --no-index --find-links "$PWD/wheels" pyarrow pyyaml orjson mhcseqs==2.63.1 mhcgnomes==3.107.2 scipy pandas scikit-learn tqdm psutil
"$py" -c 'import torch, mhcseqs; print(torch.__version__,mhcseqs.default_data_dir()); assert torch.cuda.is_available()'
sync_log
export PRESTO_GPU=H100 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# DLVM has the Python interpreter and gcc, but needs Ubuntu development headers for Triton.
gcloud storage cp "$bucket/python-headers.deb" .
echo "f5924a06298ae0689128498276d3a555e02615a4ecfa8f4417d679a097586f35  python-headers.deb" | sha256sum -c -
dpkg-deb -x python-headers.deb /opt/presto-headers
export CPATH="/opt/presto-headers/usr/include/python3.12:/opt/presto-headers/usr/include:/opt/presto-headers/usr/include/x86_64-linux-gnu/python3.12"
"$py" -u - <<'CHECK'
import torch
import torch._inductor.config
if hasattr(torch._inductor.config.triton, "coalesce_tiling_analysis"):
    torch._inductor.config.triton.coalesce_tiling_analysis = False
def tiny(x):
    return (x.sin()*x).float().sum()
x=torch.ones((256,256),dtype=torch.bfloat16,device="cuda",requires_grad=True)
loss=torch.compile(tiny,fullgraph=True)(x)
loss.backward()
assert torch.isfinite(loss) and x.grad is not None and torch.isfinite(x.grad).all()
print("Compiled CUDA forward/backward passed", torch.__version__, torch.cuda.get_device_name())
# Recheck the training backend on this exact image. Keep dropout off only
# for the numerical check, so gradients are comparable across kernels.
from torch.nn.functional import scaled_dot_product_attention
torch.backends.cuda.enable_cudnn_sdp(False)
torch.manual_seed(42)
q, k, v = [torch.randn(16, 8, 16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
out = scaled_dot_product_attention(q, k, v)
print("Attention backend", type(out.grad_fn).__name__)
assert "FlashAttention" in type(out.grad_fn).__name__
ref = ((q.float() @ k.float().transpose(-1, -2)) / (32 ** 0.5)).softmax(-1) @ v.float()
g = torch.randn_like(out)
actual = torch.autograd.grad(out, (q,k,v), g)
expected = torch.autograd.grad(ref, (q,k,v), g.float())
for name, a, b in zip(["output","dq","dk","dv"], (out,*actual), (ref,*expected)):
    rel = (a.float()-b.float()).norm()/b.float().norm()
    print("Attention relative L2", name, rel.item())
    assert rel < 0.02
CHECK
sync_log
"$py" -u preflight.py
gcloud storage cp preflight.json "$bucket/preflight.json"
# Disable cuDNN SDPA only in the training process. Dynamic sequence shapes
# otherwise build fresh forward/backward plans at almost every step.
"$py" -u -c '
import runpy, torch
torch.backends.cuda.enable_cudnn_sdp(False)
assert not torch.backends.cuda.cudnn_sdp_enabled() and torch.backends.cuda.flash_sdp_enabled()
print("Training attention: cuDNN SDPA off, FlashAttention and fallbacks available")
runpy.run_path("worker.py", run_name="__main__")
'
