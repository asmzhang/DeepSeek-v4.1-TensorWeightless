# scripts/local.sh for the MiaAI kit (f740dc9) with this repo's patches. apply.sh copies it into the kit.
# Measured setup: split FP8 KV pool of 4,194,304 tokens owned 3:2 by the two ranks, 12 streams, 1M context per stream,
# DSpark drafts on, vision sidecar on the worker, weightless GLP-27 steering at boot alpha 1.0 (any request can override
# it with glp_alpha / X-GLP-Alpha, 0 to 4; patch 0080).

WORKER=user@192.0.2.2          # SSH target of the second Spark (key-based)
# FABRIC_PEER=192.0.2.12       # Worker's ConnectX-7 IPv4 address (when WORKER is reached over another network)
MODEL_DIR="$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
WORKER_MODEL_DIR="$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw"
CONTAINER_NAME=dsv41-1214-exl3-tf
VISION_CONTAINER=dsv41-1214-vision
VISION_ON_WORKER=1             # vision sidecar on rank 1 (it owns 40 % of the pool, so it has the room)
STATE_DIR="$HOME/.local/state/dsv41-1214"

# Our engine binds 127.0.0.1:8000 behind an authenticating reverse proxy on :8888. Without a proxy, leave HOST/PORT
# at the kit defaults (0.0.0.0:8888) and set API_KEY=1.
# HOST=127.0.0.1
# PORT=8000

CONTEXT=1048576
PARALLEL=12
POOL_TOKENS=4194304
POOL_STEPS="4194304 3670016 3145728"  # step-down: a rank that refuses the pool (PoolDoesNotFit) retries at the next size
KV_SPLIT=1                     # needs patch 0084 (without it the packed split exchange serves junk replies, MiaAI #173)
KV_SPLIT_WEIGHTS=3,2           # head-heavy owners (patch 0075; 0079 for uneven owners)
CARVEOUT=1                     # GB10 display reservation (1,792 MiB a rank outside MemAvailable)
DRAFTS=1
COPY_DRAFTER=1
PF_DENSE_FP8=1
EXPERT_TOPP=""
ADAPT_BYPASS=4                 # kit default when EXPERT_TOPP is empty: no drafts in rounds of 4+ streams while they do not pay
SESSIONS=1
SESSION_SLOTS=1
SESSION_RAM_MIB=256
SESSION_DISK_GIB=128           # NVMe session tier a rank; stop.sh parks RAM sessions there (patch 0075)
FLOOR_GIB=3.5
FLOOR_HARD_GIB=2.5
SERVE_DIP_GIB=2.0
MEMGUARD_GIB=2
export PATH="$HOME/.local/bin:$PATH"   # hf CLI for prepare.sh

GLP_FILE="$HOME/steering/dsv41-1214-glp27-dom.gguf"   # the same path on both Sparks (start.sh checks the worker)
GLP_ALPHA=1.0                  # boot alpha: requests without glp_alpha get this
CLAMP_MAX_TOKENS=1             # an explicit max_tokens past the context room left is cut to that room, not refused
