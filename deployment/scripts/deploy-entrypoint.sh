#!/usr/bin/env bash
set -euo pipefail
# SSH forced-command entry point: never evaluate the requested command.
if [[ "${SSH_ORIGINAL_COMMAND:-}" =~ ^deploy[[:space:]]([0-9a-f]{40})$ ]]; then
  commit="${BASH_REMATCH[1]}"
  exec /usr/bin/python3 /home/azureuser/onenoteai-deploy/scripts/deploy_release.py "$commit"
fi
printf 'Unsupported deployment command\n' >&2
exit 2
