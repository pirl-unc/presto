#!/bin/bash
set -euo pipefail
umask 077
mkdir -p /opt/presto-run
cd /opt/presto-run
bucket=gs://presto-g1-357760984037-20261228-ce8f
exec >>/var/log/presto-job.log 2>&1
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False
sync_log() {
    tail -c 180000 /var/log/presto-job.log > latest.log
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
CHECK
sync_log
"$py" -u preflight.py
gcloud storage cp preflight.json "$bucket/preflight.json"
"$py" -u worker.py
