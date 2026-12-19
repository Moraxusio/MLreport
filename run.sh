#!/usr/bin/env bash
# Always isolate generated files from the reference results.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
root=$PWD
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mode=${1:-junyi}
case "$mode" in
    junyi) sets=(junyi);;
    full) sets=(mooc junyi ednet);;
    *) echo 'Usage: bash run.sh [junyi|full]' >&2; exit 2;;
esac
py="$(command -v "${PY:-.venv/bin/python}")" || {
    echo "Install requirements.txt in .venv or set PY to a Python interpreter." >&2
    exit 2
}
py="$(realpath -s "$py")"
mkdir -p runs
dest="$(mktemp -d "$root/runs/train.XXXXXXXX")"
echo "Experiment directory: $dest"
a=agent_paper/code
mkdir -p "$dest"/{private/agent,data,results,sources,agent_paper/tables}
cp -R scripts agent_paper "$dest/"
cp agent_paper/source/data.sha256 "$dest/sources/checksums.sha256"
cp verify.py "$dest/"
cd "$dest"
for f in data/junyi.zip data/mooc.zip private/agent/ednet.zip; do
    if [[ -f "$root/$f" ]]; then ln -s "$root/$f" "$f"; fi
done
export DEVICE="${DEVICE:-$("$py" -c 'import torch; print("cuda:0" if torch.cuda.is_available() else "cpu")')}"
if [[ "$mode" == full ]]; then
    bash scripts/download.sh
    if [[ ! -e private/agent/ednet.zip ]]; then
        curl -fsSL --retry 2 https://huggingface.co/datasets/Lucy9999/EdNet-KT1/resolve/main/EdNet-KT1.zip -o private/agent/ednet.zip
    fi
    sha256sum -c sources/checksums.sha256
    "$py" scripts/contacts.py mooc
else
    bash scripts/download.sh junyi
fi
"$py" scripts/contacts.py junyi

# Each slot handles one independent (cohort, seed) fit at a time. The default
# is sequential and needs no extra GPU. Graphs are shared read-only.
read -r -a devices <<< "${TRAIN_DEVICES:-$DEVICE}"
if (( ${#devices[@]} == 0 )); then echo "TRAIN_DEVICES is empty" >&2; exit 2; fi
fit_seed() {
    local cohort=$1 seed=$2 device=$3 script
    (cd private/agent && "$py" "$dest/scripts/sequence.py" --device "$device" "${cohort}_align:$seed")
    for script in rank evaluate audit; do
        "$py" "$a/$script.py" "$cohort:$seed"
    done
}
wait_slot() {
    local slot=$1
    if [[ -n ${pids[slot]:-} ]]; then
        if ! wait "${pids[slot]}"; then
            echo "Training failed, see $dest/${logs[slot]}" >&2
            tail -20 "${logs[slot]}" >&2
            failed=1
        fi
        unset 'pids[slot]'
    fi
}
slot=0 failed=0
pids=() logs=()
for ds in "${sets[@]}"; do
    for cohort in "$ds" "${ds}2"; do
        "$py" "$a/prepare.py" "$cohort"
        "$py" "$a/memory.py" "$cohort"
        seeds=(1729)
        if [[ "$ds" == "$cohort" ]]; then seeds+=(2027 4099); fi
        for seed in "${seeds[@]}"; do
            if (( ${#devices[@]} == 1 )); then
                fit_seed "$cohort" "$seed" "${devices[0]}"
                continue
            fi
            wait_slot "$slot"
            if (( failed )); then break 3; fi
            logs[slot]="${cohort}_$seed.log"
            echo "Training $cohort:$seed on ${devices[slot]}, see $dest/${logs[slot]}"
            fit_seed "$cohort" "$seed" "${devices[slot]}" >"${logs[slot]}" 2>&1 &
            pids[slot]=$!
            slot=$(( (slot+1) % ${#devices[@]} ))
        done
    done
done
for slot in "${!devices[@]}"; do wait_slot "$slot"; done
if (( failed )); then exit 1; fi
export DEVICE="${devices[0]}"
"$py" "$a/probe.py" "${sets[@]}"
OMP_NUM_THREADS=1 "$py" "$a/benchmark.py" "${sets[@]}"
"$py" "$a/check_data.py" "${sets[@]}" "${sets[@]/%/2}"
"$py" "$a/collect.py" "${sets[@]}"
"$py" "$a/extension.py" "${sets[@]}"
"$py" verify.py agent_paper/tables
echo "New tables: $dest/agent_paper/tables"
