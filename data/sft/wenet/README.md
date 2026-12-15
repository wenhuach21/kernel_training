# WeNet kernel SFT subset

`train.jsonl` has 12 rows and `val.jsonl` has one. Each row has chat-format `messages`, an `instance_id`, pinned source provenance, and a summary of the original runtime result. The CUDA answers are unmodified excerpts of [`WenetKernels.cu`](https://github.com/NVIDIA/FasterTransformer/blob/df4a7534860137e060e18d2ebf019906120ea204/src/fastertransformer/models/wenet/WenetKernels.cu), not complete copies of the upstream translation unit. Rows that required source repairs were left out. See the upstream [license](LICENSE) and [source attribution](NOTICE).

`recorded_runtime` describes the original checks with the project's test harness on `sm_90`; it is not a claim that the excerpts run without that harness or were tested on the architecture requested in each prompt. The harness and full receipts are not included. This small subset is not the training data used to produce the published experiment results.
