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

## License

The code and original examples in this release are under [Apache-2.0](LICENSE). This release does not include the upstream CUDA corpus, full SFT or RL splits, or KernelBench data. If you supply your own data, check the license at each source revision and retain the notices and license text required by that source.
