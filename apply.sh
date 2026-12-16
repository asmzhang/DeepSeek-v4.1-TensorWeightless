#!/usr/bin/env bash
# Apply this recipe to a clone of the MiaAI kit at f740dc9.
# Usage: ./apply.sh <kit-dir>
#   git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git kit
#   git -C kit checkout f740dc9de257266fe952ec2173fe01d8b4baa88d
#   ./apply.sh kit
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
kit=$(cd "${1:?usage: apply.sh <kit-dir>}" && pwd)
pin=f740dc9de257266fe952ec2173fe01d8b4baa88d

[[ "$(git -C "$kit" rev-parse HEAD)" == "$pin" ]] || { echo "kit HEAD is not $pin" >&2; exit 1; }
[[ -z "$(git -C "$kit" status --porcelain --untracked-files=no)" ]] || { echo "kit has local changes; start from a clean checkout" >&2; exit 1; }

for p in "$here"/patches/kit/*.patch; do
  git -C "$kit" apply --check "$p"
  git -C "$kit" apply "$p"
  echo "kit: applied $(basename "$p")"
done
cp "$here"/patches/engine/*.patch "$kit/zig/patches-upstream/"
echo "engine: copied $(ls "$here"/patches/engine/*.patch | wc -l | tr -d ' ') patches to zig/patches-upstream (prepare.sh applies them in the image build)"
if [[ -e "$kit/scripts/local.sh" ]]; then cp "$kit/scripts/local.sh" "$kit/scripts/local.sh.before-apply"; fi
cp "$here/config/local.sh" "$kit/scripts/local.sh"
echo "config: scripts/local.sh written (set WORKER and the paths)"
( cd "$here/steering" && shasum -a 256 -c SHA256SUMS )
cat <<MSG
Next:
  1. Copy steering/dsv41-1214-glp27-dom.gguf to \$HOME/steering/ on BOTH Sparks (or set GLP_FILE).
  2. Edit $kit/scripts/local.sh: WORKER, model paths.
  3. cd $kit && ./scripts/prepare.sh && ./start.sh   (stop with ./stop.sh)
MSG
