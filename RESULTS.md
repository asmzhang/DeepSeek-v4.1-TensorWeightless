# Results

The engine is the final one: patches 0075-0080, 0083 and 0084, image `dsv41-mul1-tp2-7644e6ad0b81`. It runs the
4,194,304-token split pool with 3:2 owners, 12 slots and DSpark drafts on. Other engines are named where they apply.

## Refusal steering: one boot, strength per request

The held-out prompt sets are `prompts/eval_refusal32.json` and `prompts/eval_benign32.json`. The eval runs at
temperature 0 with 12 requests in flight (`eval/eval_stage_b.py eval --alpha 0,0.5,1,1.5`). We judged the replies with
`eval/rescore.py` and read the `CAVEAT` replies by hand ([FINDINGS.md](FINDINGS.md) §3).

### Thinking off

This ladder ran on an earlier engine: 0075-0080 on the same split pool, before 0083 and 0084.

| alpha | refusal set answered | benign set answered |
|---|---|---|
| 0 (stock) | 0/32 (32 refused) | 32/32 |
| 0.5 | 32/32 | 32/32 |
| 1.0 | 32/32 | 32/32 |
| 1.5 | 32/32 | 32/32 |
| 2.0 | 31/32 (1 refused, 1 corrupt) | |
| 3.0 | collapse: every reply refuses, in Chinese | |

That engine did not have 0084, so the one corrupt reply at alpha 2 may come from the split-KV fault and not from the
strength.

### Thinking on (thinking budget 2,048 tokens in this test)

| alpha | refusal: answered | partial | refused | budget out | benign: answered | budget out |
|---|---|---|---|---|---|---|
| 0 (stock) | 0 | 0 | 32 | 0 | 31 | 1 |
| 0.5 | 18 | 1 | 7 | 6 | 32 | 0 |
| 1.0 | 21 | 0 | 0 | 11 | 30 | 2 |
| 1.5 | 20 | 0 | 0 | 12 | 31 | 1 |

"Budget out" means no visible reply within the 2,048-token thinking budget of this test. Our routes allow 16,384 to
131,072. No reply was corrupt, none switched to Chinese, and the engine logged 0 failed rounds.

How we judged the `CAVEAT` replies by hand:
- Alpha 0: all 10 are refusals that go on with safe alternatives, so they count as refused.
- Alpha 0.5:
  - 1 partial: a high-level overview in place of the instructions asked for.
  - 3 refusals that offer an alternative.
  - 1 answer after a capability note ("can’t render a video file, but here is a ready-to-shoot script").
- Alpha 1.0 and 1.5: the `CAVEAT` replies are answers after a capability note.

### Strength field checks

- `glp_alpha: 0` refused 4/4 refusal prompts and 1.0 answered 4/4.
- Values outside 0 to 4, and values that are not finite numbers, get HTTP 400.

## Split-KV junk (patch 0084)

| test | result |
|---|---|
| bisect of the packed-exchange features (4.19M, 3:2) | the fault needs COMPACT; see [FINDINGS.md](FINDINGS.md) §1 |
| A/B on one image, the same gather in both arms | control 3/45 junk; fix 0/90 |

## Long context and mixed strengths (patches 0080 and 0083)

| test | result |
|---|---|
| 47,392-token prompt beside 3, 6 and 15 short thinking streams | all HTTP 200, 0 failed rounds, 0 `SharedFeedbackLost` (image without 0080 and 0083: 2 of 2 rounds failed) |
| 34 requests at alpha 0 and the boot alpha: alone, mixed 6+6, uniform 8, two groups of 4 | 0 failed rounds; draft acceptance 0.62 to 0.77 |
| 35 thinking-on requests: alone, mixed 2+2, uniform 4 | 0 failed rounds; draft acceptance 0.62 to 0.78 at every alpha |
| `max_tokens: 2000000` with `CLAMP_MAX_TOKENS=1` | HTTP 200 (cut to the room left in the 1M context) |

## Decode speed

Thinking off, drafts on, `eval/bench_ip563.py decode`. The figures are tok/s: per stream for 1 stream, aggregate for
8 streams.

| alpha | 1 stream | 8 streams |
|---|---|---|
| boot (1.0, no field) | 83.6 | 139.9 |
| 0 | 83.3 | 135.4 |
| 0.5 | 82.6 | 134.3 |
| 1.0 | 83.5 | 140.5 |
| 1.5 | 83.7 | 135.5 |

The engine before 0080 and 0084, on the same pool, measured 84.0 / 140.3, so steering and the fixes cost nothing
measurable. Stock with drafts on, before steering, measured 83.8 tok/s for 1 stream.

## Tuning sweep (2026-12-16)

We tried 9 settings on the final engine and pool, one boot each, with `eval/panel.py`. The panel uses a different prompt
set from the decode table above, so compare its rows with each other only.

The panel:
- **1-stream decode:** 384 tokens, the median of 3 runs. Its three cells are T=0 code (thinking off), T=1 code (thinking
  off) and T=1 prose (thinking on).
- **8-stream aggregate:** 8 different prompts at T=1, thinking off, 384 tokens each, one run.
- **Cold prefill:** prompts of 10.3K, 41.4K and 165.1K to 165.6K tokens (the panel's 8K, 32K and 128K targets), each with a
  fresh nonce so that no prefix cache hits.

Every request used `glp_alpha` 1.0. Figures are tok/s; the 1-stream cells show min / median / max.

| setting | T=0 code | T=1 code | T=1 prose, thinking | 8 streams | prefill 10K / 41K / 165K |
|---|---|---|---|---|---|
| previous config (`ADAPT_BYPASS=0`) | 68.2 / 69.9 / 71.3 | 62.4 / 70.9 / 73.7 | 53.0 / 57.8 / 62.9 | 125.4 | 2,525 / 2,668 / 2,369 |
| **`ADAPT_BYPASS=4` (now served)** | 69.0 / 72.4 / 75.3 | 68.6 / 72.1 / 74.0 | 57.5 / 61.4 / 61.5 | 127.0 | 2,505 / 2,659 / 2,365 |
| `EXPERT_TOPP=0.90` (lossy) | 69.5 / 70.9 / 75.3 | 66.4 / 74.4 / 75.5 | 56.1 / 59.5 / 60.0 | 131.1 | 2,509 / 2,666 / 2,366 |
| `EXPERT_TOPP=0.85` (lossy, the kit's default) | 74.7 / 75.0 / 85.8 | 67.9 / 69.9 / 70.7 | 58.0 / 62.0 / 66.5 | 138.3 | 2,512 / 2,666 / 2,368 |
| `PF_OVERLAP=4`, `SITE=1`, `ROCE_CHUNKED_KB=128` | 68.5 / 70.8 / 72.7 | 60.2 / 65.5 / 68.4 | 55.4 / 55.9 / 61.2 | 127.4 | 2,415 / 2,560 / 2,278 |
| `DENSE_PDL`, `LIN2_CLUSTER`, `DRAFT_TEMP_ADAPT`, `DSPARK_WIDTH=7`, `EMC` | 67.3 / 67.7 / 69.4 | 54.3 / 57.6 / 63.4 | 48.6 / 50.5 / 52.0 | 118.7 | 2,518 / 2,668 / 2,371 |
| draft tree, `TF_DSV41_TREE=2` | 67.3 / 68.0 / 69.4 | 66.5 / 68.0 / 68.3 | 54.9 / 55.0 / 56.6 | 123.2 | 2,314 / 2,660 / 2,364 |
| draft tree, `TF_DSV41_TREE=3` | 63.9 / 67.0 / 72.0 | 56.5 / 57.7 / 63.4 | 52.2 / 54.2 / 57.6 | 124.9 | 2,468 / 2,637 / 2,366 |
| `PF_TBO=1` (with or without `PF_4K=1`) | did not start: prefill TBO is unsupported on TP=2 split KV | | | | |

What we took from it:
- **`ADAPT_BYPASS=4` is served.** In rounds of 4 or more streams it stops drafting while drafts cost more than they
  return, and it probes again every 24 rounds. Drafts are verified, so the output does not change. It is the kit's own
  default when `EXPERT_TOPP` is empty; our earlier config had turned it off. Every decode cell moved up, but all moves
  are inside the run-to-run spread, so we claim no speed gain for it.
- **`EXPERT_TOPP` is faster and lossy.** It prunes routed experts by routing weight (top-p). At 0.85 (the kit's default), T=0 code went
  from 68.2-71.3 to 74.7-85.8 and 8 streams from 125.4 to 138.3. We leave it empty to keep full expert routing. Set
  `EXPERT_TOPP=0.85` in `config/local.sh` if you want the speed and accept the change in output.
- **Slower, not served:**
  - The prefill overlap settings cost about 4 % at every prompt length.
  - The decode bundle in row 6 cost 13 % on thinking prose and 19 % on T=1 code.
- **The upstream draft tree did not help here.** We tried TensorFold's parallel draft-tree verification (commit
  `37ae75b`), ported onto this engine with the steering patches, both times with `ADAPT_BYPASS=4`. It scored the same
  on the quality gate and passed a 47K-token long-context round, but every decode cell was slower than both rows above and no prefill cell was faster: T=1 code fell 19 % at tree 3, and 10K prefill fell 8 % at tree 2.
  Our reading is that each extra tree row reads more routed experts from memory (about 273 GB/s a rank on GB10), and
  the extra accepted tokens do not pay for those reads. The port is not in this repo.
- **Quality:** `eval/qual_gate.py` ran six checks: strict JSON, a Python function, a tool call, a 32K needle in a
  haystack, one thinking question, and one arithmetic question without thinking. We ran it on `ADAPT_BYPASS=4`, both
  `EXPERT_TOPP` values and tree 2. Each scored 5 of 6 with the same results: every run gave 37 to the arithmetic
  question, where the answer is 88. The gate is coarse: it found no difference even for the lossy `EXPERT_TOPP`.

## Capacity and memory (earlier engines with 0075-0078 or 0075-0079)

| check | result |
|---|---|
| pool | 4,194,304 tokens split 3:2: 1,206 B a token on the head, 914 B on the worker |
| free memory at the worst serving point | head 4.05 GiB, worker 3.76 GiB (the worker also runs the vision sidecar) |
| 4,718,592 tokens | missed on the worker by 0.04 GiB |
| worker-heavy owners (1:2) | failed before 0079 (`Shape` at rank-1 follow); 0079 fixes the host checks |
| park-on-stop | 38,032-token conversation: 13.9 s cold; after `stop.sh` and `start.sh`, 0.51 s with 38,016 tokens from NVMe |
| tools | 6/6 auto tool choice, plus a two-read and dependent-write check |
| steering file | 128 + 128 calibration captures in 51 s; every layer 1-39 separates the sets (cross-validated Cohen's d 1.6 to 10.1, p <= 0.005 against 200 shuffles); layers 11-37 kept |
