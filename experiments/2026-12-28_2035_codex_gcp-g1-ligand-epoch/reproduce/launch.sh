#!/bin/bash
# Use after restoring inputs and verifying the budget. Run without --launch for preflight only.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
project=lccc-rubinsteyn-vincent-labs
bucket=gs://presto-g1-357760984037-20261228-ce8f
work="${PRESTO_GCP_WORK:-/private/tmp/presto-ligand-gcp-20261228}"
name=presto-g1-20261228-ce8f
zone=us-central1-c
mkdir -p "$work"
attempt=1
duration=43200
if [[ ${1:-} == --launch ]]; then
  echo "This recovery script requires --retry-9 and the archived step 500. New jobs require their own reservation." >&2
  exit 1
fi
if [[ ${1:-} == --retry-9 ]]; then
  attempt=9
  duration=31500
  name="$name-r9"
  digest=$(python3 -c 'import json;print(json.load(open("../results/reservation.json"))["source_sha256"])')
  [[ "$(shasum -a 256 "$work/package.tar.gz" | cut -d ' ' -f 1)" == "$digest" ]]
else
python3 package.py "$work"
(cd "$work/package" && env -u PYTHONPATH PRESTO_GPU=H100 python3 preflight.py)
cp "$work/package/preflight.json" ../results/preflight.json
COPYFILE_DISABLE=1 tar -C "$work/package" --exclude=__pycache__ --exclude='*.pyc' -czf "$work/package.tar.gz" \
    presto worker.py preflight.py descriptors.json launch.json input-sha256.json
digest=$(shasum -a 256 "$work/package.tar.gz" | cut -d ' ' -f 1)
fi
deps=$(python3 -c 'import json;print(json.load(open("../results/offline-inputs.json"))["sha256"])')
sed -e "s/BUNDLE_DIGEST/$digest/" -e "s/DEPS_DIGEST/$deps/" startup.sh > "$work/start.sh"
if [[ ${1:-} != --launch && $attempt == 1 ]]; then exit 0; fi
gcloud storage objects describe "$bucket/python-headers.deb" --format="value(size)" | grep -x "5670606"
gcloud storage objects describe "$bucket/deps.tar" --format="value(size)" | grep -x "252753920"
gcloud storage objects describe "$bucket/inputs.tar" --format='value(size)' | grep -x '1326182912'
existing=$(gcloud compute instances list --project="$project" --filter="labels.workload=presto-g1-ce8f" --format='value(name)')
[[ -z "$existing" ]] || { echo "Instance already exists"; exit 1; }
suffix=""
if [[ $attempt == 9 ]]; then
  gcloud storage objects describe "$bucket/cpp-tools.tar" --format='value(size)' | grep -x '51473920'
  gcloud storage objects describe "$bucket/snapshots/step-00500.tar" --format='value(size)' | grep -x '171315200'
  gcloud storage objects describe "$bucket/openmp.deb" --format='value(size)' | grep -x '147370'
  suffix="-r9"
  disks=$(gcloud compute disks list --project="$project" --filter="name~presto-g1-20261228-ce8f" --format='value(name)')
  [[ -z "$disks" ]] || { echo "Confirm cleanup of the first boot disk"; exit 1; }
fi
receipt="reservation$suffix.json"
[[ ! -e ../results/$receipt ]] || { echo "Reconcile prior budget before any retry"; exit 1; }
printf '{"name":"%s","zone":"%s","source_sha256":"%s","time_utc":"%s","max_seconds":%d}\n' \
 "$name" "$zone" "$digest" "$(date -u +%FT%TZ)" "$duration" > "../results/$receipt"
gcloud storage cp "../results/$receipt" "$bucket/$receipt" --if-generation-match=0
if [[ $attempt == 1 ]]; then
  gcloud storage cp "$work/package.tar.gz" "$bucket/package.tar.gz" --if-generation-match=0
fi
gcloud compute instances create "$name" --project="$project" --zone="$zone" \
    --machine-type=a3-highgpu-1g --provisioning-model=FLEX_START --request-valid-for-duration=20m \
    --max-run-duration="${duration}s" --instance-termination-action=DELETE --maintenance-policy=TERMINATE \
    --no-restart-on-failure --reservation-affinity=none --no-address --subnet=parakeet-bench-us-central1 \
    --image-project=deeplearning-platform-release --image=pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261215 \
    --boot-disk-size=180GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
    --service-account=presto-g1-20261228-ce8f@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com --scopes=storage-rw \
    --metadata=install-nvidia-driver=True,block-project-ssh-keys=TRUE \
    --metadata-from-file=startup-script="$work/start.sh" --labels=workload=presto-g1-ce8f \
    --format='json(name,zone,status,creationTimestamp,lastStartTimestamp,machineType,scheduling,guestAccelerators)' | tee "../results/instance$suffix.json"
