#!/bin/bash
# Run a shell script on the L40S box via SSM send-command and print its output.
# usage: ssm_run.sh <script-file|-> [timeout_s]
set -e
: "${INST:?set INST=<GPU instance id>}"; REGION=${REGION:-us-east-1}
SRC=${1:--}; TMO=${2:-3600}
B64=$(cat "$SRC" | base64 -w0)
PARAMS=$(python3 -c "import json,sys;print(json.dumps({'commands':['echo '+sys.argv[1]+' | base64 -d > /tmp/ssm_job.sh','sudo -iu ubuntu bash /tmp/ssm_job.sh 2>&1'],'executionTimeout':[sys.argv[2]]}))" "$B64" "$TMO")
CID=$(aws ssm send-command --region $REGION --instance-ids $INST --document-name AWS-RunShellScript \
      --parameters "$PARAMS" --timeout-seconds 600 --query Command.CommandId --output text)
while true; do
  ST=$(aws ssm get-command-invocation --region $REGION --command-id $CID --instance-id $INST --query Status --output text 2>/dev/null || echo Pending)
  case $ST in Success|Failed|Cancelled|TimedOut) break;; esac; sleep 3
done
aws ssm get-command-invocation --region $REGION --command-id $CID --instance-id $INST --query StandardOutputContent --output text
[ "$ST" = Success ] || { echo "[ssm status: $ST]"; aws ssm get-command-invocation --region $REGION --command-id $CID --instance-id $INST --query StandardErrorContent --output text | tail -20; }
