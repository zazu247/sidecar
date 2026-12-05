#!/usr/bin/env bash
# Generate the HMAC keys for the sidecar:
#   ring_*    pairwise vector-ring keys; each shared by exactly the two pods on that link.
#   reward_*  verifier -> pod reward-channel keys; each shared by the verifier and one pod
#             (proposals/reward_channel/DESIGN.md). Separate from the ring keys.
set -euo pipefail
mkdir -p secrets
for link in ring_a_to_b ring_b_to_c ring_c_to_a reward_a reward_b reward_c; do
  f="secrets/${link}.key"
  if [[ -e "$f" ]]; then echo "exists, skipping: $f"; continue; fi
  openssl rand -hex 32 > "$f"
  chmod 600 "$f"
  echo "wrote $f"
done
