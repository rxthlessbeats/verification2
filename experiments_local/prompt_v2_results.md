# Verifier prompt v2 - AppWorld train (exploratory)

Prompt: `experiments_local/prompts_v2.yaml` (requirement checklist, value checks,
"unsupported = incorrect"). Same model (alibaba/qwen3.8-flash via Vercel AI Gateway),
same Jev trajectories (`outputs/dojo-aw/train/jev.attempt1`), 4 views, 147 tasks.

All 588 checks completed:
- `outputs/prompt-v2-aw-train/verifier.attempt1-3`: pipeline runs (shared cache), 444 ok.
- `outputs/prompt-v2-aw-train/stream-retry`: the other 144 always failed at ~60 s
  (gateway closes non-streaming requests). `experiments_local/stream_retry.py` resent
  the identical stored request bodies with `stream=true` and parsed them with the
  pipeline's `parse_response`. All 144 ok (one needed a second try after invalid JSON).

Paired tasks with all four views in both runs: 144 (128 correct / 16 wrong), the same
set as the original dojo-aw train report. 95% bootstrap CI on the new values.

| View | FR old -> new | FA old -> new |
|---|---|---|
| QA | 4.7% -> 33.6% [25.8, 41.4] (6 -> 43) | 100.0% -> 81.2% [62.5, 100] (16 -> 13) |
| QEA | 0.0% -> 1.6% [0.0, 3.9] (0 -> 2) | 100.0% -> 100.0% (16 -> 16) |
| QRA | 0.8% -> 10.2% [5.5, 15.6] (1 -> 13) | 93.8% -> 87.5% [68.8, 100] (15 -> 14) |
| QERA | 0.0% -> 0.8% [0.0, 2.3] (0 -> 1) | 93.8% -> 93.8% [81.2, 100] (15 -> 15) |

Finding: v2 does not lower FA where evidence is visible (QEA, QERA). Where evidence is
hidden (QA, QRA) it catches 1-3 more wrong answers but wrongly rejects 12-37 more
correct ones. Stricter, not more accurate. The bottleneck is the verifier model.

# Stronger verifier model - AppWorld train, QEA (exploratory)

`experiments_local/model_swap.py` resent the exact original dojo-aw train QEA requests
(original prompt, same rendered trajectory, temperature 0) with only the model swapped
to anthropic/claude-opus-5.5 (streamed). Output: `outputs/model-swap-aw-train/opus-5.5-QEA`.
All 147 QEA checks (129 correct / 18 wrong). Cost about $7.4.

| Verifier | FR | FA |
|---|---|---|
| qwen3.8-flash | 0.0% (0/129) | 100.0% (18/18) |
| claude-opus-5.5 | 0.8% [0.0, 2.3] (1/129) | 77.8% [55.6, 94.4] (14/18) |

Opus catches 4 wrong answers by naming the actual mistake (used liked playlists owned by
others, never checked liked songs, built a new playlist instead of playing an existing
one). FR stays near zero, so it is more accurate, not just stricter.
Frozen for test before seeing any test result: Opus 5.5, original prompt, QEA only.

## Test and AgentDojo (QEA, Opus 5.5 vs qwen3.8-flash, same requests)

| Set | n correct / wrong | qwen FR | Opus FR | qwen FA | Opus FA |
|---|---|---|---|---|---|
| AppWorld train | 129 / 18 | 0.0% | 0.8% [0.0, 2.3] | 100.0% | 77.8% [55.6, 94.4] |
| AppWorld test | 30 sampled / 22 | 0.0% | 3.3% [0.0, 10.0] | 86.4% | 63.6% [45.5, 81.8] |
| AgentDojo train | 42 / 3 | 2.4% | 4.8% | 66.7% | 66.7% |
| AgentDojo test | 46 / 3 | 0.0% | 4.3% | 66.7% | 66.7% |

AppWorld test correct answers are a seeded random 30 of the correct pool (SAMPLE=30), so
test FR is a sample estimate. Two AgentDojo train checks are missing: Opus wrote prose
before the JSON on both tries and the pipeline parser does not guess a verdict.
Total spend after the $15 top-up: about $12.5.
