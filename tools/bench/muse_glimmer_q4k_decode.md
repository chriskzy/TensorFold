# Muse Glimmer Q4_K one-row decode comparison (synthetic)

This optional experiment uses synthetic Q4_K blocks and BF16 input with the actual family Metal shader. It never reads a checkpoint or starts a server. Compare the existing R1 to two/four logical outputs per SIMD group with identical per-logical-lane order and XOR reduction. Exact output/padding is required on every timed launch. All small-shape elements and 17 fixed samples per larger shape are independently checked by the scalar ordered reference. Timing is per GPU dispatch, not generated tokens/s. No inference/model capability is changed by the benchmark.

Run from the repository root using the macOS SDK with the Metal toolchain installed:

```sh
work=$(mktemp -d)
xcrun -sdk macosx metal -std=metal3.2 -fno-fast-math -c zig/kernels/metal/muse_glimmer/mg_q4k.metal -o "$work/kernel.air"
xcrun -sdk macosx metallib "$work/kernel.air" -o "$work/kernel.metallib"
clang -O3 -fno-fast-math -ffp-contract=off -framework Foundation -framework Metal -fobjc-arc tools/bench/muse_glimmer_q4k_decode.m -o "$work/bench"
"$work/bench" "$work/kernel.metallib" --full > "$work/timing.csv"
```

`--full` adds the synthetic 6656×202048 matrix (about 756 MB; no weights copied from any checkpoint). The CSV is K,N,output type,paired round,kernel symbol,GPU ms,wall ms. Report median within-round ratios and all fallbacks; do not compare different machines or claim end-to-end model speed. Host recording tests cover selection and optional-pipeline fallback. Formal kernel-contract registrations, planted failure controls, real checkpoint token identity and prompt/decode timing are additional gates before upstream readiness.

## Exact candidate receipt (M4 Max, 40 GPU cores)

Base `59dd1fe8b7e32c5792f5a26d5d46c01720c3a4b0`, Zig 0.17.0, Metal 3.2 strict floating point. The actual candidate shader SHA-256 is `697e151f20d307f9536cae534a6ca7facc47495dc30c6ce139d6e1beb57459c1`; metallib `aad225db8180073b84e5cc8da1dc4e9eebe1a1e9d75d3551dfadcba498f9206c`. The [raw measurement CSV](results/muse_glimmer_q4k_decode_m4max.csv) has 720 records, SHA-256 `88e9511f804b0a4e31cf75a5ab72e1b4e818d92e4de3a8b2df54b6ad7c4c3929` (16 rotating paired rounds for 15 shapes and all three variants). Exit 0: every output and stride sentinel is bit-identical to R1. The independent ordered scalar oracle passed every small-shape element and 17 fixed samples per large shape.

| K | N | Selected kernel | Median paired GPU-time reduction | Median paired wall-time reduction | GPU wins |
|---:|---:|:---|---:|---:|---:|
| 6656 | 4096 | P2 | 13.08% | 9.34% | 16/16 |
| 6656 | 19968 | P4 | 21.95% | 19.53% | 16/16 |
| 19968 | 6656 | P4 | 16.56% | 15.62% | 16/16 |
| 6656 | 202048 | P4 | 25.32% | 24.77% | 16/16 |

For contrast, K6656/N256 is 12.09% slower in P2 and 79.10% slower in P4 on GPU. All small shapes and unmeasured shapes retain R1. Two seed/control experiments with the earlier compatibility shader independently showed substantially similar GPU trends; they are not this branch's production timing receipt. `zig build test-muse-glimmer-q4k-host -j1 --summary all` passed 74/74 host tests (37 Debug, 37 ReleaseSafe). The real inference checkpoint and repository-wide kernel contract are **not** qualified by this test. No FP32 logits path or GGUF admission expansion is claimed; those are separate compatibility work on this base.

Rebased on upstream `ba89fa4d76068d974b1b09f30f21cc74eb8dd189`: all affected operator, shader, recording test and stub bytes are unchanged from the measured commit, the shader SHA remains identical, and the 74/74 host tests were rerun successfully. The 40-core model and 32-wide SIMD requirement are checked by the candidate dispatcher; any missing optional pipeline or unknown GPU core count retains the old path.

## Selective kernel-contract qualification (M4 Max)

The repository's contract runner now tests the unchanged production P2 and P4
shader source as replacements for independently compiled, unmodified R1. No
checkpoint, inference server or runtime dispatcher change is involved.

```sh
zig build test-muse-glimmer-q4k-contract-host -j1 --summary all
zig build tf-kernel-contract -Doptimize=ReleaseSafe -j1 --summary all
zig-out/bin/tf-kernel-contract --only 'muse_glimmer q4k'
```

The fixture decodes raw packed GGUF Q4_K blocks independently into float64
weights and uses synthetic BF16 activations. Every admitted launch is one row
with a 32-wide SIMD group and 128 total threads; nonfinite tests dispatch five
independent rows. Inputs have a poisoned stride pad; outputs have independent
guarded allocations. Gate 3 compares every output byte against R1, including
the four measured production dimensions and selected tile/K edge cases. The
largest synthetic weight fixture is 756,467,712 bytes; peak explicit fixture
allocation (host plus shared Metal buffer) is about 1.41 GiB, excluding
compiler/runtime overhead. The FP32 sum witness is exact before BF16 output
rounding, and also proves that FP16 or BF16 accumulators cannot pass it. An
additional witness places +2^24, -2^24 and +1 in reduction lanes so reversing
the order of the XOR tree changes the result, even when the output type is BF16.

| Gate | P2 | P4 |
|:---|:---|:---|
| Nonfinite classes | 68 nonfinite, 17 finite | 68 nonfinite, 17 finite |
| Repeat and memory guards | 5 identical repeats, unchanged inputs/guards, no overlap | same |
| Exact replacement (R1) | 10 shapes, all bytes equal | 11 shapes, all bytes equal |
| FP32 depth witness | K6656, exact; BF16 misses by 256×, FP16 overflows | K19968, exact; BF16 misses by 256×, FP16 overflows |
| Live launch limits | 128 threads, 0 threadgroup bytes | 128 threads, 0 threadgroup bytes |

Five source mutations per variant each failed its intended gate: flush
nonfinite operands, write past the output, omit the last partial tile output,
ascending instead of descending XOR, and FP16 accumulators. The mutant source
never supplies the R1 baseline. The live limit gate covered three actual
entries (R1, P2 and P4), with the harness's two standard negative launch
controls also caught. Declared launch records passed across M1–M5 families;
this is not a device execution claim for every Apple chip.

Exact execution receipt, 2026-12-23, base
`fbb00d4e2e364993d13725b8a191cc2c64e3857d`, Zig 0.17.0,
Apple M4 Max `applegpu_g16`, seed `0x6b63`:
compile-only 43/43 steps, executable SHA-256
`9db176974d2d06667d6c2d1caee5d4e1eb6dcbd2b2b010286156737a1ba308b9`.
The [raw selective device receipt](results/muse_glimmer_q4k_contract_m4max.txt)
has exit 0: 2 kernels pass, 0 fail, 0 known findings, 10 controls red as
planted, 0 missed, 0 limit problems. A first sandboxed invocation skipped
because it had no Metal device; the receipt is from the native invocation.
The direct independent host fixture passed 17/17 tests. The named combined host gate passed 40/40 (17 reference/import tests,
2 source-control tests, 21 filtered launch/import tests). A follow-up adds
one exact inventory test: missing/extra controls or kernels and empty
selection must be rejected. That test passed; the other three suites were
cache hits. See the [host receipt](results/muse_glimmer_q4k_contract_host.txt)
(41 tests across the two invocations). The follow-up adds only tests and
their build dependencies, not executable behavior. The reported gate durations are correctness
runner durations, not performance benchmarks. Offline Gate 5 compiler
qualification, full suite, real-checkpoint token identity and served-model
throughput are not established by this selective test.
