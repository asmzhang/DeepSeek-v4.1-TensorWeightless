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
