#!/bin/bash
set -euo pipefail
umask 077
mkdir -p /opt/presto-run /opt/presto-run/tmp
cd /opt/presto-run

bucket="__BUCKET__"
run_prefix="__RUN_PREFIX__"
only_class="__ONLY_CLASS__"
inputs_uri="__INPUTS_URI__"
eval_assets_uri="__EVAL_ASSETS_URI__"
netmhc_uri="__NETMHC_URI__"
bundle_digest="__BUNDLE_DIGEST__"
inputs_digest="__INPUTS_DIGEST__"
eval_assets_digest="__EVAL_ASSETS_DIGEST__"
netmhc_digest="__NETMHC_DIGEST__"
deps_digest="9b313b3269d1a0104f34ad8025ae7a3fc2f016b31047e001d501138a61c6ea53"

exec >>/var/log/presto-netmhc-sota.log 2>&1
export HOME=/root
export TMPDIR="$PWD/tmp"
export NETMHC_BUNDLE_TMPDIR="$PWD/tmp"
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False

sync_log() {
    tail -c 200000 /var/log/presto-netmhc-sota.log > latest.log || true
    gcloud storage cp --quiet latest.log "$run_prefix/latest-$only_class.log" >/dev/null 2>&1 || true
}

finish() {
    code=$?
    trap - EXIT
    set +e
    echo "[netmhc-sota] Worker exit $code at $(date -u)"
    sync_log
    gcloud storage cp --quiet /var/log/presto-netmhc-sota.log "$run_prefix/attempt-$(hostname).log"
    systemctl poweroff --no-block
    exit "$code"
}
trap finish EXIT

echo "[netmhc-sota] Starting $(hostname) ($(nproc) vCPUs) at $(date -u)"
(while sleep 30; do sync_log; done) &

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

gcloud storage cp "$netmhc_uri" netmhc-bundle.tar.gz
echo "$netmhc_digest  netmhc-bundle.tar.gz" | sha256sum -c -
tar -xzf netmhc-bundle.tar.gz
rm -f netmhc-bundle.tar.gz

gcloud storage cp "$bucket/shared/toolchain/deps.tar" .
echo "$deps_digest  deps.tar" | sha256sum -c -
tar -xf deps.tar
rm -f deps.tar

/usr/bin/python3 -m venv --without-pip --system-site-packages /opt/presto-env
py=/opt/presto-env/bin/python
export NETMHC_BUNDLE_HOME="$PWD/netmhc-bundle"
export PATH="$NETMHC_BUNDLE_HOME/bin:/opt/presto-env/bin:$PATH"
export MHCSEQS_DATA="$PWD/catalog"
export PYTHONPATH="$PWD:$PWD/vendor"
export PIP_NO_INDEX=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

"$py" -m pip install --disable-pip-version-check --no-index --find-links "$PWD/wheels" \
    pyarrow pyyaml orjson mhcseqs==2.63.1 mhcgnomes==3.107.2 scipy pandas scikit-learn tqdm psutil

echo "[netmhc-sota] Verifying all 6 Linux x86_64 NetMHC binaries:"
for cmd in netMHCpan-4.2c netMHCpan-4.2e netMHCpan-4.2f netMHCIIpan-4.3b netMHCIIpan-4.3h netMHCIIpan-4.3k; do
    echo -n "  $cmd -> "
    "$cmd" --version
done

"$py" -c 'import mhctools, mhcseqs, presto; print("Imports OK:", mhctools.__file__, mhcseqs.default_data_dir())'
sync_log

"$py" -u worker.py --only-class "$only_class"
