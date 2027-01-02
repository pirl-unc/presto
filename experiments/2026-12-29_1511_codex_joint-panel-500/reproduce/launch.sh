#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
project=lccc-rubinsteyn-vincent-labs
root=gs://pirl-presto/runs/2026-12-29_1511_codex_joint-panel-500
attempt=${1:-preflight}
work=${JOINT_WORK:-/private/tmp/presto-joint-panel-20261229}
tag=presto-joint-c500-29
zone=us-central1-c
name=$tag-$attempt
test "$attempt" == preflight || test "$attempt" == r2 || test "$attempt" == r3
sha=$(python3 -c 'import json;print(json.load(open("gpu-package.json"))["package"])')
test "$(shasum -a 256 "$work/study.tgz" | cut -d ' ' -f 1)" = "$sha"
sed -e "s/__ATTEMPT__/$attempt/g" -e "s/__DIGEST__/$sha/g" startup.sh > "$work/startup-$attempt.sh"
bash -n "$work/startup-$attempt.sh"
if [[ "$attempt" == preflight ]]; then exit 0; fi
seconds=25200
if [[ "$attempt" == r3 ]]; then
    test -s ../results/reservation-r2.json
    seconds=10200
fi
test ! -e "../results/reservation-$attempt.json"
vms=$(gcloud compute instances list --project="$project" --filter="name~$tag" --format='value(name)')
disks=$(gcloud compute disks list --project="$project" --filter="name~$tag" --format='value(name)')
[[ -z "$vms" && -z "$disks" ]]
gcloud storage cp --if-generation-match=0 "$work/study.tgz" "$root/$attempt/private/study.tgz"
printf '{"name":"%s","zone":"%s","max_seconds":%s,"digest":"%s","time":"%s"}\n' \
 "$name" "$zone" "$seconds" "$sha" "$(date -u +%FT%TZ)" > "../results/reservation-$attempt.json"
gcloud storage cp --if-generation-match=0 "../results/reservation-$attempt.json" "$root/$attempt/reservation.json"
gcloud compute instances create "$name" --project="$project" --zone="$zone" \
    --machine-type=a3-highgpu-1g --provisioning-model=FLEX_START --request-valid-for-duration=15m \
    --max-run-duration="${seconds}s" --instance-termination-action=DELETE --maintenance-policy=TERMINATE \
    --no-restart-on-failure --reservation-affinity=none --no-address --subnet=parakeet-bench-us-central1 \
    --image-project=deeplearning-platform-release --image=pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261215 \
    --boot-disk-size=180GB --boot-disk-type=pd-balanced --boot-disk-auto-delete \
    --service-account=presto-wave-l-20261229@lccc-rubinsteyn-vincent-labs.iam.gserviceaccount.com \
    --scopes=storage-rw --metadata=install-nvidia-driver=True,block-project-ssh-keys=TRUE \
    --metadata-from-file=startup-script="$work/startup-$attempt.sh" --labels=workload=$tag \
    --format='json(name,zone,status,creationTimestamp,lastStartTimestamp,machineType,scheduling,guestAccelerators)' \
    | tee "../results/instance-$attempt.json"
