# Final Experiment Summary

This file records the protocol that produced the results reported for the course project. It is
not a full development diary.

## Research question

Does adding a bounded response-length cost to an exact-accuracy reward make a language model's
reasoning more concise without reducing its ability to transfer across surface changes or adapt
when a premise changes the correct answer?

## Final protocol

| Component | Final choice |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` |
| Revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Hardware/precision | Colab T4, FP16 |
| Adaptation | rank-16 LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Optimizer | GRPO with four completions per prompt |
| Conditions | `gamma = 0`, `0.4`, and `0.6` |
| Reward | `accuracy - gamma * tokens / 4096` |
| Training | 20 steps per condition, seed 11 |
| Main data | 24 train families; 12 held-out test families with three variants each |
| Secondary data | four harder held-out puzzles |
| Evaluation | one sampled completion per test record, evaluation seed 101 |
| Uncertainty | 10,000 bootstrap resamples clustered by puzzle family |

Each condition was initialized independently from the same pinned base revision. The dataset,
prompt, decoding policy, training budget, LoRA settings, and evaluation procedure were matched.
Only the reward coefficient differed.

## Why the variants matter

- **Original:** a held-out logical problem.
- **Surface:** names change while logical structure and solution remain the same.
- **Premise:** one premise changes, the puzzle remains uniquely solvable, and the correct
  assignment changes.

Surface performance measures invariance to irrelevant presentation changes. Premise performance
tests whether the model updates its answer when the underlying structure changes. The
obsolete-assignment diagnostic checks whether a premise response simply repeats the original
solution.

## Development decisions retained in the final design

- A 72-response development probe selected a 4,096-token completion budget. The correct-response
  p95 was about 1,992 tokens, 110% headroom required 2,192 tokens, and no probe response was
  truncated.
- Initial five-step pilots did not establish shortening for the smaller candidate penalties. The
  deadline-focused main comparison therefore fixed `gamma = 0.4` and `gamma = 0.6` before final
  test access as moderate and stronger cost conditions.
- The original 4B proposal was reduced to the 1.7B model because the available Colab L4/T4
  hardware could not reliably run the larger GRPO workload. The final model and prompt were then
  recalibrated as a new experimental lineage rather than mixing results across models.

## Main results

| Condition | Correct | Accuracy | Mean tokens | Original + surface | Original + premise |
|---|---:|---:|---:|---:|---:|
| Accuracy only | 35/36 | 97.2% | 1,639.3 | 91.7% | 91.7% |
| `gamma = 0.4` | 34/36 | 94.4% | 1,661.6 | 83.3% | 91.7% |
| `gamma = 0.6` | 34/36 | 94.4% | 1,604.6 | 83.3% | 100.0% |

Relative to accuracy-only training, the `gamma = 0.4` condition was 22.3 tokens longer (95% family
bootstrap interval `[-67.5, 116.8]`) and the `gamma = 0.6` condition was 34.8 tokens shorter
(`[-141.8, 66.2]`). Both accuracy differences were -2.8 percentage points, and their intervals
also included zero. These measurements do not establish a reliable length or accuracy effect.

All conditions achieved 100% accuracy on the changed-premise variants, conditional adaptation was
100%, and the obsolete-assignment rate was 0%. The observed errors were malformed or truncated
outputs missing the required final answer block, not incorrect assignments inside valid blocks.

On the four secondary harder puzzles, accuracy-only and `gamma = 0.4` scored 4/4; `gamma = 0.6`
scored 3/4. This set is descriptive because it is too small for a strong comparison.

## Interpretation boundary

The completed study supports the claim that these trained adapters adapted to answer-changing
premises in this task. It does not show that the tested penalties reliably improved reasoning
efficiency. The single training seed, 20-step training budget, 12-family test set, one model, and
completion-token proxy limit broader claims. Generated reasoning traces are observable outputs,
not direct evidence about hidden computation or human cognition.
