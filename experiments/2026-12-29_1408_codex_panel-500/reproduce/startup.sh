#!/bin/bash
set -euo pipefail
umask 077
mkdir -p /opt/panel
cd /opt/panel
root=gs://pirl-presto/runs/2026-12-29_1408_codex_panel-500
attempt=__ATTEMPT__
log=/var/log/presto-panel.log
exec >>"$log" 2>&1
export HOME=/root CLOUDSDK_CORE_DISABLE_PROMPTS=1 CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=3
publish() {
    tail -c 150000 "$log" > status.log
    gcloud storage cp --quiet status.log "$root/$attempt/status.log" >/dev/null 2>&1 || true
}
end() {
    code=$?
    trap - EXIT
    set +e
    echo "EXIT $code at $(date -u +%FT%TZ)"
    publish
    gcloud storage cp --quiet "$log" "$root/$attempt/done.log"
    systemctl poweroff --no-block
    exit "$code"
}
trap end EXIT
echo "START $(hostname) at $(date -u +%FT%TZ)"
(while sleep 45; do publish; done) &
gcloud storage cp --quiet "$root/private/study.tgz" .
echo "__DIGEST__  study.tgz" | sha256sum -c -
tar -xzf study.tgz
gcloud storage cp --quiet gs://pirl-presto/shared/toolchain/deps.tar .
echo "9b313b3269d1a0104f34ad8025ae7a3fc2f016b31047e001d501138a61c6ea53  deps.tar" | sha256sum -c -
tar -xf deps.tar
/usr/bin/python3 -m venv --without-pip --system-site-packages /opt/panel-env
export PATH="/opt/panel-env/bin:$PATH" MHCSEQS_DATA="$PWD/catalog" PIP_NO_INDEX=1
py=/opt/panel-env/bin/python
"$py" -m pip install --disable-pip-version-check --no-index --find-links "$PWD/wheels" \
    pyarrow pyyaml orjson mhcseqs==2.63.1 mhcgnomes==3.107.2 scipy pandas scikit-learn tqdm psutil
export PYTHONPATH="$PWD:$PWD/study/reproduce"
for i in $(seq 1 60); do if nvidia-smi; then break; fi; sleep 10; done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
test "$(nvidia-smi -L | wc -l)" -eq 1
if [[ "$attempt" == r2 ]]; then
    gcloud storage ls --recursive "$root/r1/" > previous
fi
for stage in scratch warm; do
    export PANEL_RESULT="$PWD/$stage" PANEL_WORK="$PWD/work-$stage"
    mkdir -p "$PANEL_RESULT" "$PANEL_WORK"
    cp base/* "$PANEL_RESULT/"
    ln -sf "$PWD/inputs.pickle" "$PANEL_WORK/inputs.pickle"
    unset PANEL_EMA
    if [[ "$stage" == warm ]]; then export PANEL_EMA="$PWD/ema.pt"; fi
    if [[ "$attempt" == r2 ]] && grep -Fxq "$root/r1/$stage.tgz" previous; then
        gcloud storage cp --quiet "$root/r1/$stage.tgz" .
        tar -xzf "$stage.tgz"
    fi
    echo "Stage $stage $(date -u +%FT%TZ)"
    for arm in C0 C1 C2 C3 C4 C5; do
        if [[ "$attempt" == r2 ]] && grep -Fxq "$root/r1/checkpoints/$stage/$arm/latest.pt" previous; then
            mkdir -p "$PANEL_WORK/$arm"
            gcloud storage cp --quiet "$root/r1/checkpoints/$stage/$arm/latest.pt" "$PANEL_WORK/$arm/latest.pt"
        fi
        "$py" -u study/reproduce/run.py --device cuda --arms "$arm"
        tar -czf "$stage.tgz" "$stage"
        gcloud storage cp --quiet "$stage.tgz" "$root/$attempt/$stage.tgz"
        gcloud storage cp --quiet "$PANEL_WORK/$arm/latest.pt" "$root/$attempt/checkpoints/$stage/$arm/latest.pt"
    done
    "$py" -u study/reproduce/array_check.py --device cuda
    "$py" -u study/reproduce/diagnostics.py --device cuda
    tar -czf "$stage.tgz" "$stage"
    gcloud storage cp --quiet "$stage.tgz" "$root/$attempt/$stage.tgz"
    echo "DONE $stage $(date -u +%FT%TZ)"
    publish
done
