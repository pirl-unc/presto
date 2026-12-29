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
py=""
for cand in /opt/conda/bin/python /opt/conda/envs/pytorch*/bin/python /opt/pytorch/bin/python /opt/venv/bin/python /usr/bin/python3; do
    if [[ -x "$cand" ]] && "$cand" -c 'import torch,sys; print(torch.__version__,sys.version); assert sys.version_info>=(3,11) and torch.cuda.is_available()'; then
        py=$cand
        break
    fi
done
if [[ -z "$py" ]]; then
    /usr/bin/python3 -m venv /opt/presto-env
    py=/opt/presto-env/bin/python
    "$py" -m pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
else
    # DLVM ships CUDA PyTorch and pip in Ubuntu's externally managed system Python.
    # Reuse both and keep newly installed packages isolated in the job environment.
    "$py" -m venv --without-pip --system-site-packages /opt/presto-env
    py=/opt/presto-env/bin/python
fi
export PATH="$(dirname "$py"):$PATH"
"$py" -m pip install --disable-pip-version-check pyarrow pyyaml orjson 'mhcseqs>=2.63.0' 'mhcgnomes>=3.107.2' scipy pandas scikit-learn tqdm psutil
mhcseqs data install catalog
export PRESTO_GPU=H100 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$py" -u preflight.py
gcloud storage cp preflight.json "$bucket/preflight.json"
"$py" -u worker.py
