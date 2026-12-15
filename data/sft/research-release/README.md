# CUDA kernel SFT research release

| Split | Train | Validation | Terms |
| --- | ---: | ---: | --- |
| [`permissive`](permissive) | 3,810 | 440 | See the applicable upstream license files for each row. |
| [`noncommercial`](noncommercial) | 13 | 3 | NVIDIA instant-ngp license: noncommercial research or evaluation only. |

This release selects 4,266 of the 5,345 rows in the local verified kernel-only SFT splits without altering their chat messages or reassigning them between train and validation. Each included CUDA answer matched an excerpt from its pinned upstream source file, either verbatim or after accounting for leading standard-library or CUDA Toolkit includes and line indentation or trailing whitespace. Non-verbatim excerpts list those changes in `changes_from_upstream`. Each row points to its source, bundled upstream license or notice files, and source-file attribution where present. These paths are relative to this directory. The repository's Apache-2.0 license does not replace the row-level terms. Do not mix the noncommercial split into a dataset intended for commercial use.

[`source-audit.json`](source-audit.json) records the first, verbatim-only pass by repository. [`adaptation-audit.json`](adaptation-audit.json) records the second pass over rows not accepted in the first. [`source-exceptions-audit.json`](source-exceptions-audit.json) records targeted checks of FasterTransformer's vendored CUB (under its own BSD file headers), tiny-cuda-nn, and FlashInfer's PCIe IPC sources. Rows with unverified adaptations or unresolved license and notice provenance remain excluded. An exclusion does not mean research use is prohibited. `recorded_runtime` describes the original project checks with their harness on the listed GPU architecture; no new tests or full receipts are included here. The earlier WeNet subset overlaps with this release, so do not concatenate the two without deduplicating by `instance_id`. The published format experiment used different splits.

[`file-notice-audit.json`](file-notice-audit.json) records a further file-by-file review of selected TensorRT-LLM and FlashInfer kernels. The TensorRT-LLM CSA2 excerpts retain the embedded FlashMLA MIT notice as well as the NVIDIA Apache-2.0 notice.

[`remaining-audit-summary.json`](remaining-audit-summary.json) records the disposition of all 1,275 rows left after that release. Of those, 103 were included, 712 require tracing answer changes, and 460 still need a file-level license or attribution determination.

[`lineage-audit-summary.json`](lineage-audit-summary.json) records 55 further additions from those 460. The added SGLang excerpts were also matched against the pinned FastVideo source; the KTransformers source file identifies its pinned ggml ancestor. Both sets include the applicable upstream license files.

[`tilelang-deepgemm-audit.json`](tilelang-deepgemm-audit.json) records 38 more additions. The TileLang precision-tool source was introduced in September 2025, after the collaboration period noted in its MIT license. The vLLM excerpts retain their attribution to the pinned MIT-licensed DeepGEMM ancestor. There are now 1,079 unpublished rows.
