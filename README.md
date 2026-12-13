# Hardware-Aware LLM Inference on a Tesla T4

**YZM 513 · Project 2 · Track B: Optimising Inference**

Does using fewer bits make a language model faster, or does it mainly help the model fit in GPU memory? This project benchmarks **Qwen2.5-1.5B-Instruct** on an **NVIDIA Tesla T4**, comparing FP16, INT8, and 4-bit NF4 under the same inference workload.

**Main finding:** FP16 delivered the highest median output throughput in all 12 matched workload comparisons. NF4 used the least peak GPU memory. INT8 saved memory relative to FP16, but it was slower in this setup.

## Results at a glance

Representative workload: **512 input tokens per request, batch size 8, and 128 generated tokens per request**. Performance figures are medians over 10 timed runs, except for p95 latency. Throughput is aggregated across the batch.

| Configuration | Output throughput (tokens/s) | Batch latency, p50 (s) | Batch latency, p95 (s) | Peak allocated (GiB) | Peak reserved (GiB) | GSM8K correct* |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | **146.95** | **6.97** | **7.59** | 3.36 | 3.43 | **72/100** |
| INT8 | 40.58 | 25.24 | 25.42 | 2.17 | 2.25 | **72/100** |
| 4-bit NF4 | 107.51 | 9.53 | 10.09 | **1.61** | **1.67** | 69/100 |

*Quality was measured separately at batch size 1 on the same 100 held-out GSM8K questions, using numeric exact match. The three-question difference does not establish a general quality loss or equivalence.*

At this workload, NF4 reserved **about 51% less GPU memory** than FP16 while delivering **about 27% lower output throughput**. That makes NF4 a useful option when memory is the binding constraint; when memory is available and throughput is the priority, FP16 is the better choice in this benchmark.

## Experimental design

- **Baseline:** FP16, batch size 1, KV cache enabled, and eager PyTorch execution with the SDPA math attention backend.
- **Interventions:** bitsandbytes INT8 and 4-bit NF4 weight quantization; static batching as a separate experimental factor.
- **Workloads:** 128, 512, and 1,024 input tokens × batch sizes 1, 2, 4, and 8. Performance runs use greedy decoding and a fixed 128-token output per request.
- **Protocol:** three warm-up runs and ten synchronized timed runs per condition, giving **36 conditions and 360 performance measurements**. The same model revision, GPU type, and measurement protocol were used for matched comparisons.
- **Metrics:** time to first token, prefill and decode throughput, total output throughput, batch latency and its spread, peak allocated and reserved GPU memory, and held-out quality. GPU utilization was sampled in separate runs.

## What the GPU measurements showed

| Workload | FP16 | INT8 | 4-bit NF4 |
|---|---:|---:|---:|
| 128 input tokens, batch 1 | 46% | 30% | 36% |
| 512 input tokens, batch 8 | 98% | 37% | 94% |

These are median `nvidia-smi` utilization samples for **two workloads**, not measurements of all 36 conditions or of VRAM occupancy.

In a separate short FP16–INT8 profiler comparison at 512 input tokens and batch size 8, **about 90% of INT8’s extra decode time fell in intervals with no recorded GPU activity**. The trace shows where the additional time accumulated. It does not isolate a single cause, and the short profiled run should not be treated as a substitute for the main latency benchmark.

## Reproduce or inspect the results

**Replay the saved measurements without a GPU.** From the extracted delivery package, which contains `yzm513_swarm.py`, `demo_selector.py`, `YZM513_Proje2/`, and `verified/`, run:

```bash
python yzm513_swarm.py YZM513_Proje2 demo_output
python demo_selector.py
```

The first command audits the archived runs and reconstructs the summaries in `demo_output/`. The selector demo uses saved benchmark results to compare feasible settings: it chooses **NF4 at 2 GiB** and **FP16 at 4 GiB** for the same example workload. It does not launch new inference or measure live serving latency.

**Rerun the GPU experiment.** Open the benchmark notebook in a Tesla T4 Colab runtime. Check the GPU and software versions, then run the environment setup, FP16 checks, performance matrix, and held-out evaluation in order. Use a fresh output directory to avoid mixing new runs with archived measurements. The recorded environment includes PyTorch 2.14.1+cu130, Transformers 5.22.1, Accelerate 1.15.0, bitsandbytes 0.50.2, and datasets 4.8.5. The Qwen model revision was pinned to `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

### Where to find the evidence

| File in the delivery package | What it contains |
|---|---|
| `verified/performance_raw_verified.csv` | All 360 timed performance runs |
| `verified/performance_by_condition.csv` | Latency, throughput, and memory summaries for all 36 conditions |
| `verified/quality_by_question.csv` | Per-question outcomes for the three configurations |
| `YZM513_Proje2/` | Archived experiment records, environment logs, and the original FP16 profile |
| `requirements-archive.txt` | Recorded dependency versions for the GPU environment |

## Limitations and next steps

The results apply to this model, software stack, and Tesla T4 under **warm, static-batch inference**. The benchmark does not include network or queueing latency, cold model startup, or a second GPU. The p95 figures are descriptive summaries of ten runs per condition, not serving guarantees. Quality was evaluated at batch size 1, and the selector was demonstrated by replay rather than validated on live traffic.

Next steps are to sample GPU utilization across the full matrix, profile all three configurations under matched workloads, and test the selector against fixed FP16 and NF4 settings on unseen requests.

## References

- [YZM 513 Project 2: Hardware-Aware AI Systems](https://github.com/adaskin/hpc-for-ai-course/blob/main/projects/project2-hardware-aware-ai/project2_hardware-aware-ai.md)
- [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [GSM8K: Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168)
