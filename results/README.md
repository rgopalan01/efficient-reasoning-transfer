# Reported Results

This directory contains compact, reviewable artifacts from the completed experiment. Large raw
predictions, model adapters, checkpoints, and environment captures remain outside Git.

## Files

- `main_test_metrics.csv`: aggregate measurements for the 36-instance main test set.
- `harder_metrics.csv`: descriptive measurements for the four harder puzzles.
- `figures/experimental_design.*`: final experimental pipeline shown in the report.
- `figures/accuracy_length_main.*`: observed accuracy/length results and family-bootstrap token
  intervals.
- `figures/variant_pair_success_main.*`: accuracy by variant and paired transfer success.
- `figures/make_experimental_design.py`: regenerates the design figure.
- `figures/make_result_figures.py`: regenerates the two main result figures from the frozen
  aggregate values.

The main analysis itself was computed from saved prediction JSONL files by
`src/effreason/analyze.py`, with 10,000 bootstrap draws that resampled complete puzzle families.
The plotting helper retains the resulting frozen aggregate values so the exact report figures can
be regenerated without committing raw model outputs.

## Main comparison

| Condition | Accuracy | Mean completion tokens | Surface pair success | Premise pair success |
|---|---:|---:|---:|---:|
| Accuracy only | 97.2% | 1,639.3 | 91.7% | 91.7% |
| `gamma = 0.4` | 94.4% | 1,661.6 | 83.3% | 91.7% |
| `gamma = 0.6` | 94.4% | 1,604.6 | 83.3% | 100.0% |

The token differences relative to accuracy-only were +22.3 for `gamma = 0.4` (95% interval
`[-67.5, 116.8]`) and -34.8 for `gamma = 0.6` (`[-141.8, 66.2]`). Neither interval excluded zero.
