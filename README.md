# Kernel Training

Experimental supervised fine-tuning (SFT) and reinforcement learning (RL) tools for CUDA kernel generation. The RL package includes GRPO, rejection fine-tuning (RFT), self-distillation, rollout generation, and rewards based on agreement with PyTorch reference outputs and optional speedup.

## Try the examples

Install a CUDA-enabled PyTorch build for your system first. Training and CUDA evaluation also require a compatible NVIDIA GPU and the CUDA toolkit.

```sh
python -m pip install -e ".[train]"
python -m kernel_training.rl.selftest
python -m kernel_training.rl.run_rl --help
```

`examples/vector_add.jsonl` and `examples/square.jsonl` are original, KernelBench-style reference tasks. Each file contains one `name`, `level`, and `code` record. This is a format demo, not a benchmark or a statistically useful training split.

```sh
python -m kernel_training.rl.run_rl --model YOUR_CHAT_MODEL --train-data examples/vector_add.jsonl --eval-data examples/square.jsonl --out runs/demo --steps 1 --tasks-per-step 1 --group-size 2 --reward-workers 1 --reward-mode correctness
```

`examples/sft.jsonl` shows the same operators as chat-formatted CUDA answers for `scripts/kb_experiment/sft.py`. No GPU verification receipts are included. The standalone CUDA parity scorer (`kernel-training-reward`) requires a separately supplied harness bundle.

**Execution warning:** The RL reward worker and parity scorer execute Python or native code. A subprocess and a timeout are not security boundaries. Only run code you trust, or use a dedicated, externally isolated environment with no credentials or access to sensitive files.

## Datasets and experiments

- [CUDA kernel SFT research release](data/sft/research-release/README.md): 2,296 samples with pinned upstream sources and bundled license notices, including six samples restricted to noncommercial research or evaluation.
- [WeNet kernel SFT subset](data/sft/wenet/README.md): 12 training rows and one validation row with pinned source and upstream attribution.
- [SFT answer-format experiment](data/experiments/sft_format/README.md): aggregate KernelBench results for kernel-only, runnable-program, and mixed formats.

## License

The project code and original examples are under [Apache-2.0](LICENSE). See the dataset directory for its upstream license and notices. This release does not include the full CUDA corpus or SFT/RL splits, or the KernelBench task sources.
