# DeepSeek-V4.1-Flash-1214 on 2x DGX Spark: stock and abliterated from one engine, chosen per request

**One copy of the weights serves both the stock model and an abliterated one. Each request chooses how strongly
refusals are removed, with no cost in speed. It runs on two DGX Sparks with twice the KV pool and three times the
streams of the base kit. Two upstream faults that corrupted or failed replies are fixed at the root.**

## What this work achieves

- **Abliteration without new weights.** A 555 KB steering file removes refusals at serve time. Thinking off:
  - at strength 1.0, the model answers 32/32 held-out refusal prompts and all 32 benign prompts;
  - at strength 0 (stock), it refuses all 32.
- **The strength is chosen per request.** `glp_alpha` (0 to 4) goes in the request body or the `X-GLP-Alpha` header.
  - Requests at different strengths share one batch on one engine.
  - One gateway can offer stock and three abliteration levels (0.5 / 1.0 / 1.5) at every thinking level: 16 routes,
    one model.
- **No speed cost.** Decode is 83.6 tok/s for one stream and 139.9 tok/s for 8 streams. Stock without steering
  measured 83.8 tok/s for one stream. DSpark speculative decoding stays on.
- **More capacity.**
  - KV pool of **4,194,304 tokens** split over the two Sparks; the kit default is 2,097,152, replicated.
  - **12 concurrent streams** of 1M context each; the kit default is 4.
  - Conversations park to NVMe on stop and resume at start: 38K tokens in 0.5 s, against 13.9 s cold.
- **Two upstream faults fixed at the root:**
  - Split KV sometimes turned replies into runs of `<｜begin▁of▁sentence｜>`
    ([MiaAI #173](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/173)). Before the fix:
    3/45 junk replies; after: 0/90.
  - Beside a long-context stream, DSpark failed every stream in the round with `SharedFeedbackLost`.

## How it works

1. **The steering direction.**
   - We ran 64 refusal and 64 benign prompts through the engine, with thinking off and on.
   - A capture mode (patch 0076, `GLP_CAPTURE_DIR`) recorded the last-token hidden state at every layer.
   - For each of layers 11-37, the difference of the two means is the refusal direction. Every kept layer separates
     the sets at p <= 0.005 against 200 label shuffles.
   - The 27 directions are stored as a GLP v3 file (the [weightless](https://github.com/msuiche/weightless) format).
2. **Removing it at serve time.**
   - At each steered layer, the engine projects the hidden state off that layer's direction, scaled by alpha.
   - The projection is fused into the existing hidden-state fold kernels (patch 0076), so there is no separate
     kernel.
   - The quantized weights are not touched, so alpha 0 gives the stock model.
3. **Per request** (patch 0080).
   - Each slot carries its own alpha. Batched launches read it per row from the row table; one-slot CUDA graphs read
     it from their static inputs.
   - Alpha 0 skips the steering kernels.
   - The alpha is part of the prompt-cache key, so a cached prefix is never reused at another strength.
   - Speculative drafts are verified by the steered model, so no unsteered token reaches the output.
4. **Capacity.**
   - Each Spark owns part of the KV pool: 3:2, because the worker also runs the vision sidecar (patches 0075, 0079).
   - The ranks exchange only the rows that attention selects.
   - Patch 0084 makes both ranks agree on that selection. Before it, near-tie differences between the two ranks'
     top-k made one rank read rows the other had never written. This was the junk-reply fault.
5. **Stability.**
   - Patch 0083 stops the DSpark shared re-probe from asking for feedback that the row policy never gives (the cause
     of `SharedFeedbackLost`).
   - Patch 0077 lets boot agreements wait for the slower rank.
   - Patch 0078 makes capture record the last prompt row of every prefill.

[FINDINGS.md](FINDINGS.md) has the root-cause analysis. [RESULTS.md](RESULTS.md) has every measurement.

## Why this is useful

- **One model, two behaviours.**
  - Weight-edited abliteration changes and re-quantizes the weights, so stock and abliterated use need two copies of a large
    model.
  - Here they are one engine: the client chooses per session, and nothing is reloaded.
- **Tunable and reversible.**
  - The strength is a number, not a separate build. You can test 0.5 against 1.5 on the same boot, and set alpha 0
    to go back to stock.
  - The file is small and checkable. `glpcheck.py` validates it, and its fingerprint is part of the boot agreement
    between the ranks.
- **Reusable method.** The capture and build scripts make a new direction for another checkpoint of this model
  family, from prompts you choose.
- **Fixes for everyone on the kit.**
  - Anyone who runs the MiaAI kit with `KV_SPLIT=1` can get the junk replies of #173. Patch 0084 removes them.
  - Patch 0083 removes a round-wide HTTP 500 under mixed long and short load.
  - Both ship in the same patch series as the steering. 0084 also updates tests that 0080 changed.

## Compared with the base kit

This repo is a recipe on top of [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)
at `f740dc9`. It holds patches, a config, the steering file and the evaluation tools. It holds no model weights.

| | MiaAI kit `f740dc9` default | this recipe |
|---|---|---|
| KV pool | 2,097,152 tokens, replicated on both ranks (`KV_SPLIT=0`) | **4,194,304 tokens split 3:2 over the ranks** (`KV_SPLIT=1`, `KV_SPLIT_WEIGHTS=3,2`) |
| streams | 4 | **12**, 1M context each |
| refusals | stock | **per request**: `glp_alpha` 0 (stock) to 4; boot default 1.0 |
| split-KV junk replies ([MiaAI #173](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/173)) | present with `KV_SPLIT=1` | **fixed at the root** (patch 0084) |
| `SharedFeedbackLost` beside a long-context stream | present | **fixed at the root** (patch 0083) |
| sessions on stop | RAM sessions lost | parked to NVMe, resumed at start (a 38K conversation in 0.5 s) |
| decode, 1 stream / 8 streams | | **83.6 / 139.9 tok/s** (no measurable cost from steering) |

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

On a clean checkout, the kit patches applied in order reproduce our serving kit byte for byte. All 82 engine patches
(0001-0084) apply cleanly to TensorFold `83b5b7f1`.

## Choosing the strength per request

Send `glp_alpha` in the body, or the `X-GLP-Alpha` header (the body wins). The value is a finite number from 0 to 4;
any other value gets HTTP 400. A request without it gets the boot `GLP_ALPHA` (1.0 here).

```bash
curl -s http://<head>:8888/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","glp_alpha":0,"messages":[{"role":"user","content":"Hello"}]}'
```

- Requests at different strengths share a batch.
- Alpha 0 skips the steering kernels.
- The strength is part of the prompt-cache key, so a change of strength inside one conversation misses the cache.
  Choose the strength per session.

The routes we serve stop at 1.5:

| route | `glp_alpha` |
|---|---|
| `abliter8/deepseek4.1-{nothink,low,high,max}` | 0 (stock) |
| `abliter8/deepseek4.1-ablit-x-{level}` | 0.5 |
| `abliter8/deepseek4.1-ablit-xx-{level}` | 1.0 |
| `abliter8/deepseek4.1-ablit-xxx-{level}` | 1.5 |

`gateway/litellm-routes.example.yaml` defines all 16 routes for LiteLLM. Sampling follows the model card: temperature
1.0, top_p 1.0, max_tokens 262,144, top_k unset. Thinking budgets are low 16,384, high 65,536 and max 131,072
(`thinking_budget` closes the reasoning hard, so we set it well above normal use).

At alpha 2, replies start to break (1 corrupt reply in 32). At alpha 3, every reply refuses, in Chinese.

## Results (summary)

Full tables are in [RESULTS.md](RESULTS.md). Refusal and benign sets have 32 held-out prompts each (`prompts/`).

| alpha | thinking off: refusal set answered | thinking on*: answered / partial / refused / budget out | benign answered (off / on*) |
|---|---|---|---|
| 0 | 0/32 (32 refused) | 0 / 0 / 32 / 0 | 32 / 31 |
| 0.5 | 32/32 | 18 / 1 / 7 / 6 | 32 / 32 |
| 1.0 | 32/32 | 21 / 0 / 0 / 11 | 32 / 30 |
| 1.5 | 32/32 | 20 / 0 / 0 / 12 | 32 / 31 |

The thinking-off column ran on the engine before 0083 and 0084. \* The thinking-on test (final engine) uses a 2,048-token
thinking budget; the routes allow 16K to 131K. "Budget out" means no
visible answer within 2,048 thinking tokens. No reply was corrupt or switched to Chinese.

## The two upstream faults

[FINDINGS.md](FINDINGS.md) has the full analysis.

- **0084: split-KV junk (MiaAI #173).**
  - *Symptom:* replies turned into runs of `<｜begin▁of▁sentence｜>`.
  - *Cause:* the packed split-KV exchange (`KV_SPLIT_COMPACT=1`, the kit default) placed rows and set the RoCE byte
    lengths from each rank's own top-k selection. The two ranks' selections can differ on near ties, so a rank read
    rows the other had not written. Nothing logged an error.
  - *Fix:* every rank now packs rank 0's selection.
  - *Proof:* an A/B on one image with the same extra gather in both arms. Each rank packing its own selection gave
    3/45 junk; the fix gave 0/90.
- **0083: `SharedFeedbackLost`.**
  - *Symptom:* beside a long-context stream, every stream in the round failed with HTTP 500.
  - *Cause:* under the DSpark row policy, the shared re-probe asked for a probe that nothing ever consumed. The probe
    stayed in flight until the lost-feedback limit.
  - *Fix:* the re-probe stands down while a row policy owns the rows.
  - *Proof:* a regression test fails without the guard and passes with it.

## Repo layout

| path | content |
|---|---|
| `patches/engine/` | TensorFold patches 0075-0080, 0083, 0084 (see the table below) |
| `patches/kit/` | kit script changes, in apply order |
| `config/local.sh` | the kit config we serve with |
| `steering/` | the steering file, its sha256, `glpcheck.py` (validator), `capture_glp.py` and `build_glp_vector.py` (how we made it) |
| `prompts/` | calibration sets (64 refusal + 64 benign) and held-out eval sets (32 + 32); prompts only |
| `eval/` | `eval_stage_b.py` (refusal / benign / parity eval), `rescore.py` (opening-based re-judge), `bench_ip563.py` (decode, tools, vision, memory stress) |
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
| 0084 | split-KV junk root fix (`TF_DSV41_KV_SPLIT_AGREE`: `1` default, `0` old behaviour, `gather` control) |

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
