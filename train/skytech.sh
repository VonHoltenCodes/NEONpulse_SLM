#!/usr/bin/env bash
# Run a command in SkyTech's WSL training env (~/neonpulse-slm), after syncing
# train/*.py and sft/*.jsonl there.  Usage from the repo root on devbase1:
#   train/skytech.sh python train/train_lora.py --name notes-v0
#   train/skytech.sh python train/eval_bench.py --name notes-v0 --adapter runs/notes-v0/adapter
#   DETACH=1 train/skytech.sh <cmd>   # long run, survives SSH; check with: train/skytech.sh --log
# SkyTech's SSH shell is PowerShell, so the WSL call goes as -EncodedCommand.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${SKYTECH_HOST:-skytech}
DISTRO=${SKYTECH_DISTRO:-Ubuntu-26.04}
STAGE='C:\Users\tvonh\npslm-stage'
if [ "${1:-}" = --log ]; then
  ssh "$HOST" "Get-Content $STAGE\\run.log -Tail ${2:-15}" | sed 's/\r//'
  exit
fi
ssh "$HOST" "New-Item -ItemType Directory -Force -Path $STAGE | Out-Null"
scp -q train/*.py sft/train.jsonl sft/bench.jsonl "$HOST:npslm-stage/"
CMD="$*"
RUN=$(mktemp)
cat > "$RUN" <<EOF
set -e
cd ~/neonpulse-slm && mkdir -p train sft
cp /mnt/c/Users/tvonh/npslm-stage/*.py train/
cp /mnt/c/Users/tvonh/npslm-stage/*.jsonl sft/
. .venv/bin/activate
export HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
( $CMD ) || { echo "RUN FAILED (exit $?)"; exit 1; }
EOF
scp -q "$RUN" "$HOST:npslm-stage/run.sh"
if [ "${DETACH:-0}" = 1 ]; then
  # Long runs: start the job through WMI (Win32_Process.Create) so it lives outside
  # the SSH session and survives a disconnect, with nothing left scheduled.
  # Output goes to npslm-stage\run.log (tail it with: train/skytech.sh --log).
  printf '@echo off\r\nwsl.exe -d %s -- bash /mnt/c/Users/tvonh/npslm-stage/run.sh > %s\\run.log 2>&1\r\necho FINISHED >> %s\\run.log\r\n' \
    "$DISTRO" "$STAGE" "$STAGE" > "$RUN.cmd"
  scp -q "$RUN.cmd" "$HOST:npslm-stage/run.cmd"
  PS="\$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='cmd.exe /c $STAGE\\run.cmd'}; 'started pid ' + \$r.ProcessId + ' (rc ' + \$r.ReturnValue + ')'"
else
  PS="wsl.exe -d $DISTRO -- bash /mnt/c/Users/tvonh/npslm-stage/run.sh 2>&1"
fi
ENC=$(printf '%s' "$PS" | iconv -t UTF-16LE | base64 -w0)
ssh "$HOST" "powershell -NoProfile -EncodedCommand $ENC" 2>&1 | sed 's/\r//' | tr -d '\000' \
  | grep -v -E '^\s*$|CLIXML|^<Objs'
