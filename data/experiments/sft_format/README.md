# SFT answer-format experiment

[`results.csv`](results.csv) records the aggregate results of an earlier experiment with Qwen3-4B on 19 KernelBench Level 1 tasks. The LoRA runs used rank 16, alpha 32, dropout 0.05, 2,000 training rows, and 125 optimizer steps. The kernel-only and runnable-program runs used the same instances; the mixed run used 1,000 instances in both formats. Evaluation used greedy generation with a 1,536-token limit and checked outputs against the reference with `atol=rtol=0.01`.

The kernel-only format passed 4 of 19 tasks, versus 3 for the mixed format and 1 each for the runnable-program format and the untuned baseline. The small evaluation set makes a one-task difference hard to interpret. These are historical aggregate counts, not a rerun with the public SFT subset. Raw predictions, task sources, exact training splits, and checkpoints are not included.
