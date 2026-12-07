# NUMA-local Q3_K and MXFP4 weights

The in-house branch `inhouse/numa-moe-repack` provides opt-in Q3_K and MXFP4 packing on CPU NUMA tensor-parallel devices. On the dual-socket Skylake-SP validation host, both release backends reproduced the tested candidate's complete FP32 vocabularies and token histories across 504 batched and 63 sequential positions per model. The same fixtures compared with plain kernels show the numerical differences documented below.

## Build and run

Use an x86-64 Linux host with local CPU NUMA devices and a native release build. From the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_CPU_REPACK=ON -DGGML_OPENMP=ON -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build -j28 --target llama-server llama-bench test-numa-q3 test-numa-mxfp4 test-numa-q4 test-numa-format-switches test-numa-expert-transfers
ctest --test-dir build -R 'test-numa-' --output-on-failure
```

For Qwen3-235B-A22B-Q3_K_M on the research host:

```sh
export GGML_CPU_NUMA_DEVICES=1
export GGML_CPU_NUMA_REPACK=1
export GGML_CPU_NUMA_REPACK_Q3_K=1
export GGML_CPU_NUMA_REPACK_MXFP4=0
MODEL="$HOME/models/Qwen3-235B-A22B-Q3_K_M/Qwen3-235B-A22B-Q3_K_M-00001-of-00003.gguf"
numactl --physcpubind=0-55 ./build/bin/llama-server -m "$MODEL" \
  -sm tensor -dev NUMA0,NUMA1 --repack -t 56 -tb 28 -np 1 -c 4096 \
  -fa on --fit off --load-mode mmap --offline --no-webui --host 127.0.0.1
```

For GPT-OSS-120B use `MODEL="$HOME/models/gpt-oss-120b-MXFP4.gguf"`, `GGML_CPU_NUMA_REPACK_MXFP4=1` and `GGML_CPU_NUMA_REPACK_Q3_K=0`. The unqualified `GGML_CPU_NUMA_REPACK` switch controls Q4_K. Each switch defaults to off and accepts the literal value `1` to enable it. `--no-repack` disables extra weight buffers. Use the existing CPU affinity map on this host. Let the NUMA devices allocate their own weight shards. On a different host verify CPU IDs with `lscpu -e=CPU,SOCKET,CORE,NODE`.

For a loader audit add `--log-verbosity 5` to the server command, or `--verbose` to llama-bench. Each startup `NUMA repack:` line gives a NUMA buffer, format, actual shard count and packed bytes for that allocation. Sum lines per device and type for the model. Effective eligibility depends on the loaded tensors in each GGUF. The filename describes the model's overall quantization.

For a matched short-context benchmark use `-dev NUMA0/NUMA1` with the bench tool:

```sh
numactl --physcpubind=0-27 ./build/bin/llama-bench -m "$MODEL" -sm tensor \
  -dev NUMA0/NUMA1 --repack 1 --load-mode mmap -fa 1 -t 28 -b 512 -ub 512 \
  -p 512 -n 96 -r 3 -o jsonl --verbose
```

## Layout and integration

* The model loader marks repeating constant weights used for ordinary or indexed matrix multiplication. The meta backend selects eligible contiguous, unviewed, single-segment shards split on axis 0 or 1. The CPU hook checks the underlying NUMA allocation, format switch, local shape, ISA and available upstream tensor traits. Canonical fallback remains available.
* A packed alias shares the original allocation and lifetime. Its transfer callbacks implement canonical reads, partial updates, strided writes and clear. The weight footprint stays equal to the canonical footprint. Packing can increase model load time.
* Q3_K uses 16-row AVX-512F/BW tiles. Each 256-column superblock holds one original FP16 scale per row. Four six-bit group scales occupy three bytes. Eight three-bit biased codes occupy three bytes across the two nibble halves. Each 32-bit SIMD lane corresponds to one output row. Widening unsigned-byte by signed-byte multiplies use Q8_K activations. Subtracting four times the original Q8 group sum recovers signed Q3. The four-row GEMM path accepts GGML's interleaved Q8_K operand. Layout and inner loop reside in `ggml/src/ggml-cpu/arch/x86/numa-q3.h`.
* MXFP4 uses upstream `block_mxfp4x8` with eight exponents and eight-byte interleaved nibble payloads. AVX2 lookup-table GEMV and GEMM already implement the E2M1 dot against Q8_0. The NUMA adapter reuses the upstream packer and adds its inverse. Each local weight row must be a whole number of canonical blocks and each output dimension must be divisible by the tile height.
* Both formats use the CPU_REPACK graph dispatch and its indexed expert scheduler. Upstream scheduling and activation quantizers therefore also affect performance and rounding. The ordinary CPU backend retains its existing default selection.

## Evidence on the two-socket Xeon Gold 6132

At 28 physical threads, short-context means over three llama-bench repetitions were:

| GGUF | Compared modes | Prompt 512 (tokens/s) | Decode 96 (tokens/s) |
|---|---|---:|---:|
| Qwen3-235B-A22B-Q3_K_M | Q4-only → Q4 + Q3 | 29.55 → 35.53 | 5.79 → 8.68 |
| GPT-OSS-120B-MXFP4 | Plain TP → MX | 76.85 → 104.12 | 19.59 → 25.34 |
| Qwen3-32B-Q4_K_M | Q4-only → all switches | 35.67 → 35.66 | 7.47 → 7.55 |

In the Qwen expert-gate replay, holding the canonical Q3 dot fixed while switching to the packed expert scheduler raised reused-weight throughput from 15–19 to 59 GB/s per socket. With that scheduler held fixed, the Q3 tile reached 124–127 GB/s. With eight rotating sets the corresponding ranges were 24–25, 49–50 and 53–54 GB/s. These rates count logical weight bytes consumed by the operation.

The maintained Q4-only revision `0d2cc3dd` reached 35.80/7.44 prompt/decode tokens/s on the same dense 32B benchmark. At 56 threads, enabling all format switches reproduced the archived Q4-only dense reference exactly across 63 full vocabularies.

On GPT, the summed gate, up and down expert intervals fell from 25.63 to 14.74 ms per generated token on socket 0 and from 26.80 to 14.87 on socket 1. Each profile captured 288 decode graphs per socket. Both sockets execute concurrently. These master-thread intervals include worker synchronization.

Qwen's real single-slot server processed three 512-token suffixes at a 4096-token cached depth. Q4-only and Q4 + Q3 averaged 3.95 and 5.48 decode tokens/s respectively (64 generated per request). Qwen repacked 376 Q3_K and 186 Q4_K weight shards per socket. GPT repacked 108 MXFP4 shards per socket, covering all three expert projections in 36 layers.

On the 235B Q4 + Q3 configuration at 28 threads, the same PP512 and TG96 measurements at populated depths of 4096, 16384 and 32768 tokens were 22.00/5.63, 10.47/2.29 and 6.09/1.07 tokens/s. At 32K the median decode RSS was 116.9 GiB with zero swap. Two complete PCM intervals in the second decode repeat measured 94.2 GB/s controller reads, 0.13 GB/s incoming UPI and 99% local requests. The matched Q4-only decode rates at those depths were 4.35, 2.17 and 1.04 tokens/s. GPT-OSS plain TP versus MX at the same depths reached 14.61/17.23, 8.96/10.90 and 5.94/6.54 decode tokens/s.

GPT's real server averaged 15.44 → 20.04 decode tokens/s at short context and 11.93 → 15.65 with a 4096-token cached prefix. At short context, synchronized package-plus-DIMM energy per generated token was 43.90 → 27.58 J on Qwen (Q4 → Q4+Q3) and 14.81 → 10.89 J on GPT (plain TP → MX). Separate controller passes measured 11.31 → 11.29 and 3.74 → 3.73 GB read/token respectively.

Across the sampled real layer-0 projections, packed arithmetic agreed with an independent FP64 decode of the same quantized operands within 1.6e-7 relative L2. The MX packed storage and all outputs of the tested graphs also matched ordinary upstream CPU_REPACK bit for bit. Full-model logits vary: Qwen Q4-only vs Q4 + Q3 retained 489/504 batched top tokens and 59/63 sequential top tokens. GPT plain TP vs MX retained 499/504 and 61/63. The GPT stock CPU vs stock TP control retained 502/504 and 62/63. Full-model comparisons use identical token histories.

At GPT's highest-KL batched and sequential positions, layer tracing reproduced every stored vocabulary logit in both modes. The first changed expert set was at layer 3 in the batched case and layer 10 in the sequential case. In total 12 of 35 captured batched layers and 17 of 36 sequential layers changed their selected set. Smaller hidden-state differences were already present before those changes.

On the research host, `~/numa-research/formats-2026-12-06/measured.md` and `journal.md` contain the full table, raw data paths, workload placement and the status of additional tests.

## Arithmetic and upstream maintenance

The CTests check byte-for-byte reconstruction, unusual metadata bits, partial transfers, missing expert IDs, GEMV, four-row GEMM, tails and routed/broadcast MoE inputs. Each sampled dot is compared with an independent FP64 decode of canonical weights and the exact quantized activation operand. The four-row input is reconstructed from the upstream quantizer. Full-model routing and decision-boundary effects require separate validation.

On this x86 build the canonical Q3 dot keeps eight FP32 partial sums and combines them at the end. The packed kernel sums the integer products of each 256-weight block before one FP32 fused multiply-add per output row. The largest possible absolute integer block sum is 4,194,304, exactly representable in FP32. An independent scalar replay on 1,024 actual Qwen dots reproduced both kernels exactly with their respective reduction orders. The two orders yielded different FP32 results for 793 dots. This accounts for local rounding on those samples. Full-model comparisons also include activation quantization and expert selection.

`test-numa-expert-transfers` sends three experts through the two-device meta buffer, replaces one expert, then reads back all bytes. It covers both split axes and a 15-row-per-rank fallback. The same test runs with `GGML_CPU_REPACK=OFF`.

Use actual tensor slices in either test with `GGUF TENSOR_NAME RANK SPLIT_AXIS [ACTIVATIONS.f32]` after the test executable. The last argument contains contiguous float input rows at the local input width. Example:

```sh
./build/bin/test-numa-mxfp4 "$HOME/models/gpt-oss-120b-MXFP4.gguf" \
  blk.0.ffn_gate_exps.weight 0 1
```

When integrating upstream, review storage and graph-dispatch changes in `ggml-backend-meta.cpp`, the CPU alias registration, the CPU_REPACK traits in `repack.cpp`, and the model loader's tensor-use classification. Recheck the upstream MXFP4 block and Q8 interleave definitions. Run all NUMA CTests, actual-model tensor replay, full-logit comparisons and matched model benchmarks before promoting a revision.
