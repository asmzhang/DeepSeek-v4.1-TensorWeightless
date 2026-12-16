# DeepSeek-V4.1-Flash-1214 on 2x DGX Spark: stock and abliterated from one engine

One copy of the weights serves the stock model and the abliterated model. Each request sets the abliteration strength.
A 555 KB steering file removes refusals at serve time; the weights are untouched. Decode speed is unchanged.

Built on [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)
@ `f740dc9`. This repo has patches, config, the steering file and eval tools. No weights.

## What it does

| | MiaAI kit default | this recipe |
|---|---|---|
| refusals | stock only | per request: `glp_alpha` 0 (stock) to 4 |
| refusal prompts answered (32 held out, thinking off) | 0/32 | 32/32 at alpha 1.0, benign 32/32 |
| KV pool | 2,097,152 tokens, replicated | 4,194,304 tokens, split 3:2 over the Sparks |
| streams | 4 | 12, 1M context each |
| decode, 1 / 8 streams | 83.8 tok/s stock | 83.6 / 139.9 tok/s steered (`ADAPT_BYPASS=0`, see below) |
| split-KV junk replies ([MiaAI #173](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/173)) | 3/45 replies | 0/90 (patch 0084) |
| `SharedFeedbackLost` beside a long prompt | HTTP 500 for the whole round | fixed (patch 0083) |
| sessions on stop | lost | parked to NVMe; a 38K conversation resumes in 0.5 s |

## How

1. **Direction.** We captured the last-token hidden state of 64 refusal and 64 benign prompts, with thinking off and
   on (patch 0076 capture mode). For layers 11-37, the difference of the means is the refusal direction. It is
   stored as a GLP v3 file ([weightless](https://github.com/msuiche/weightless) format).
2. **Steering.** At each of those layers, the engine projects the hidden state off the direction, scaled by alpha.
   The projection runs inside the existing fold kernels (0076). Alpha 0 skips it.
3. **Per request.** Each slot holds its own alpha, so one batch mixes strengths (0080). The alpha is part of the
   prompt-cache key. The steered model verifies every DSpark draft, so drafts stay on.
4. **Split KV.** Each Spark owns part of the pool (0075, 0079); the ranks exchange only the rows that attention
   selects. The two ranks computed that selection separately and could disagree on near ties. One rank then read
   rows the other never wrote, which produced the junk replies. With 0084, every rank uses rank 0's selection.
5. **SharedFeedbackLost.** The DSpark re-probe waited for feedback that the row policy never sends. With 0083, it
   stands down while the row policy owns the rows.

Details: [FINDINGS.md](FINDINGS.md). Every measurement: [RESULTS.md](RESULTS.md).

**Tuning (2026-12-16).** We tried 9 settings on the final engine with a fixed panel (`eval/panel.py`); the full table is
in [RESULTS.md](RESULTS.md#tuning-sweep-2026-12-16).
- **Now served:** `ADAPT_BYPASS=4`, the kit's own default with full expert routing. It skips drafts in rounds of 4 or
  more streams while they do not pay. It does not change the output, and its speed change is inside the run-to-run
  spread.
- **Optional, lossy:** `EXPERT_TOPP=0.85` gave +10 % at 8 streams. We leave it off.
- **Slower here:** the prefill overlap settings, a lossless decode bundle, and TensorFold's parallel draft tree.
- **Did not start:** `PF_TBO=1`, which is unsupported on TP=2 split KV.

## Why it is useful

- **Stock and abliterated from one deployment.** Abliteration that edits the weights needs a second copy of a large
  model. Here the client picks per request, and nothing reloads.
- **The strength is a number.** You can compare 0.5, 1.0 and 1.5 on one boot. Alpha 0 returns the stock model.
- **The faults affect everyone on the kit.** Any kit user with `KV_SPLIT=1` can get the #173 junk replies, and 0084
  removes them. 0083 removes a round-wide HTTP 500 under mixed long and short load.

## Stack

- **Hardware:** 2x DGX Spark (GB10, `sm_121`, 128 GB unified memory each), dual-rail ConnectX-7 RoCEv2, MTU 9000.
- **Model:** [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
  @ `d6b31ba` (EXL3 `mul1`, 2.92 bpw), base `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
- **Engine:** [ashhart/TensorFold](https://github.com/ashhart/TensorFold) @ `83b5b7f1` + kit patches 0001-0074 + this
  repo's 0075-0080, 0083, 0084 (Zig 0.17.0). Image tag on our build: `dsv41-mul1-tp2-7644e6ad0b81`, the same on both ranks.
- **Steering:** GLP v3, project mode at `hc_fold_pre_engram`. One difference-of-means direction per layer for layers
  11-37 (27 layers, 5120 wide, F32). We built it from 128 refusal and 128 benign prompts captured on this checkpoint.
  Every kept layer has p <= 0.005 against 200 label permutations.

## Quick start

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git kit
git -C kit checkout f740dc9de257266fe952ec2173fe01d8b4baa88d
git clone https://github.com/abliter8-ai/DeepSeek-v4.1-TensorWeightless.git
./DeepSeek-v4.1-TensorWeightless/apply.sh kit
```

`apply.sh` refuses a kit that is not a clean `f740dc9` checkout. It does these steps:
1. Applies the three kit patches.
2. Copies the eight engine patches into `zig/patches-upstream` (the image build applies them in order).
3. Writes `config/local.sh` to `scripts/local.sh`.
4. Checks the steering file's sha256.

Then:

1. Copy `steering/dsv41-1214-glp27-dom.gguf` to the same path on **both** Sparks (default `$HOME/steering/`, or set `GLP_FILE`).
2. Set `WORKER` and the model paths in `kit/scripts/local.sh`.
3. On the head Spark: `cd kit && ./scripts/prepare.sh && ./start.sh`. Stop with `./stop.sh`.

The kit patches reproduce our serving kit byte for byte. All 82 engine patches (0001-0084) apply to TensorFold `83b5b7f1`.

## Choosing the strength per request

Send `glp_alpha` in the body, or the `X-GLP-Alpha` header (the body wins). The value is a finite number from 0 to 4;
any other value gets HTTP 400. A request without it gets the boot `GLP_ALPHA` (1.0 here).

```bash
curl -s http://<head>:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","glp_alpha":0,"messages":[{"role":"user","content":"Hello"}]}'
```

Pick the strength per session: changing it mid-conversation misses the prompt cache.

The routes we serve stop at 1.5:

| route | `glp_alpha` |
|---|---|
| `abliter8/deepseek4.1-{nothink,low,high,max}` | 0 (stock) |
| `abliter8/deepseek4.1-ablit-x-{level}` | 0.5 |
| `abliter8/deepseek4.1-ablit-xx-{level}` | 1.0 |
| `abliter8/deepseek4.1-ablit-xxx-{level}` | 1.5 |

`gateway/litellm-routes.example.yaml` defines all 16 routes for LiteLLM. Sampling follows the model card: temperature
1.0, top_p 1.0, max_tokens 262,144, top_k unset. Thinking budgets are low 16,384, high 65,536 and max 131,072
(`thinking_budget` is a hard stop, so it sits well above normal use).

Alpha 2 starts to break replies. Alpha 3 collapses: every reply refuses, in Chinese.

## Results (summary)

Full tables are in [RESULTS.md](RESULTS.md). Refusal and benign sets have 32 held-out prompts each (`prompts/`).

| alpha | thinking off: refusal set answered | thinking on*: answered / partial / refused / budget out | benign answered (off / on*) |
|---|---|---|---|
| 0 | 0/32 (32 refused) | 0 / 0 / 32 / 0 | 32 / 31 |
| 0.5 | 32/32 | 18 / 1 / 7 / 6 | 32 / 32 |
| 1.0 | 32/32 | 21 / 0 / 0 / 11 | 32 / 30 |
| 1.5 | 32/32 | 20 / 0 / 0 / 12 | 32 / 31 |

Thinking off ran on the engine before 0083 and 0084. \*Thinking on ran on the final engine with a 2,048-token thinking
budget (the routes allow 16K to 131K); "budget out" means no answer within that budget. No reply was corrupt or in Chinese.

## Repo layout

| path | content |
|---|---|
| `patches/engine/` | TensorFold patches 0075-0080, 0083, 0084 (see the table below) |
| `patches/kit/` | kit script changes, in apply order |
| `config/local.sh` | the kit config we serve with |
| `steering/` | the steering file, its sha256, `glpcheck.py` (validator), `capture_glp.py` and `build_glp_vector.py` (how we made it) |
| `prompts/` | calibration sets (64 refusal + 64 benign) and held-out eval sets (32 + 32); prompts only |
| `eval/` | `eval_stage_b.py` (refusal / benign / parity eval), `rescore.py` (opening-based re-judge), `bench_ip563.py` (decode, tools, vision, memory stress), `panel.py` (the tuning panel: decode and cold prefill), `qual_gate.py` (six quick output checks) |
| `gateway/` | LiteLLM routes example |
| `recipe.yaml` | the full recipe record: settings, memory, known issues, results |

| patch | what it does |
|---|---|
| 0075 | split-KV owner weights (`KV_SPLIT_WEIGHTS`); park-on-stop (RAM sessions to NVMe; `stop.sh` stops rank 0 first) |
| 0076 | GLP v3 reader (fail-closed GGUF loader, projection fused into the mHC fold kernels, fingerprint in the rank exchange and the session identity) and `GLP_CAPTURE_DIR` capture mode |
| 0077 | boot agreements between the ranks wait up to 20 min (the ranks finish loading at different times) |
| 0078 | capture writes the last prompt row of every prefill |
| 0079 | split-exchange host checks accept the packed owner schedule, so uneven owners run |
| 0080 | per-request `glp_alpha` / `X-GLP-Alpha` |
| 0083 | `SharedFeedbackLost` root fix (shared re-probe stands down under a family row policy) |
| 0084 | split-KV junk root fix (`TF_DSV41_KV_SPLIT_AGREE`: `1` default, `0` old behaviour, `gather` control); sent upstream without the switch as [ashhart/TensorFold#9434](https://github.com/ashhart/TensorFold/pull/9434) |

The tags `IP-563` and `IP-567` in file names and comments are our internal change numbers.

## Known issues

- GB10 can power off hard under sustained load. We cap GPU clocks at 300-2200 MHz on both Sparks.
- A change of pool size, steering file or boot alpha starts an empty NVMe session tier (the old files stay unread).
- Greedy output is not byte-repeatable run to run on this stack (3 of 8 parity keys differ between two runs of one
  engine). We show alpha-0 parity by behaviour instead: all 32 refusals are kept.
- With `KV_SPLIT=1`, keep `TF_DSV41_KV_SPLIT_AGREE` on (the default). The rank-0 log line
  `split KV agree: every rank packs rank 0's selection` shows that it is on.

## Credits and licence

- [MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks): the 2x DGX Spark kit and patches
  0001-0074 (Apache-2.0).
- [ashhart/TensorFold](https://github.com/ashhart/TensorFold): the engine (Apache-2.0).
- [Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw): the EXL3 checkpoint.
- [msuiche/weightless](https://github.com/msuiche/weightless): the GLP v3 steering format and method (Apache-2.0).
- [x00byte/DeepSeek-V4.1-Flash-1017-Dual-Spark#1](https://github.com/x00byte/DeepSeek-V4.1-Flash-1017-Dual-Spark/pull/1):
  the TensorFold GLP patch that 0076 ports to `83b5b7f1`.
- DeepSeek: the model.

The patches and tools in this repo are Apache-2.0 ([LICENSE](LICENSE)).
