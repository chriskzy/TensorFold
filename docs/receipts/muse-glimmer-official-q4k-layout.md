# Official Muse Glimmer 1.5 Q4_K compatibility investigation

Local test of pinned official text GGUF (15,686,273,440 bytes; SHA-256 ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91) found the first complete quantized-global implementation loaded and generated tokens but failed two basic prompts. Do not interpret the observed 8.2 tokens/sec as useful inference performance. The same local file's GGUF vocabulary and HF tokenizer vocabulary agree for all 202,048 IDs. Installed llama.cpp build 11429 refuses its inkling2 pre-tokenizer, so it cannot serve as the real-model reference.

The upstream converter changes two representation details versus unconverted Hugging Face weights: it folds the four layer norm offsets into the stored scales and permutes Q/K rows into interleaved rotary pairs. The native Metal path must not add the folded offset again or apply split-half RoPE to interleaved projections. Final norm stays unshifted. This patch parameterizes those two layout details, only for the strict official quantized profile, retaining legacy HF/underscore defaults. It also checks architecture-specific context, dimensions, routing pattern, rotary frequency, epsilon, logit multiplier and softcap against the loaded configuration, in addition to exact Q/K norm and tensor checks.

Independent synthetic GPU controls: shifted and raw norm paths (pre, post, fused) matched bit-for-bit for equivalent inputs; interleaved rotary layout mapped exactly to split-half Q/K and V cache output for zero and nonzero theta. Existing kernel and synthetic decode checks remain intact. Host official metadata mutation tests reject wrong scale and pattern. Real model retest is still required before claiming accuracy or throughput success.

Primary reference: [llama.cpp Muse Glimmer converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/muse_glimmer.py), [llama.cpp Muse Glimmer graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/muse-glimmer.cpp), [official model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). No model weights redistributed.

## Independent current-upstream synthetic compatibility qualification

Rebased only the five compatibility changes on upstream
`ba89fa4d76068d974b1b09f30f21cc74eb8dd189`. This branch deliberately
does not include the row-tile scheduling or P2/P4 decode optimization.
The official-only learned norm check now rejects nonfinite F32/BF16
norms after shape/type/exact-BF16 admission; legacy underscore profile
behavior remains unchanged.

```sh
zig build test-muse-glimmer-q4k-host -j1 --summary all
zig build compile-muse-glimmer-official-q4k-metal -j1 --summary all
zig build test-muse-glimmer-official-q4k-metal -j1 --summary all
```

Zig 0.17.0, Apple M4 Max, 2026-12-23. The earlier upstream
`compile-muse-glimmer-q4k-metal` build-step function is present but no
longer registered in the current build graph. The new compile-only target
qualifies the actual focused device test artifact and Metal library (no
device execution). All fixture weights and activations are generated in
memory, without opening or loading a real checkpoint.

| Verification | Observed |
|:--|:--|
| Host admission/dispatch/oracle | 82/82 tests, 41 Debug + 41 ReleaseSafe |
| Focused test and metallib compile | 26/26 steps, no execution |
| Focused actual-device tests | 7/7 passed (6 selected cases plus root), 0 skipped |
| FP32 Q4_K logits | 50 cases, 28,224 exact output bits, 0 stray writes |
| Embedding gather and RMS | 43,008 BF16 values, worst 0 ULP; invalid ID and stride controls |
| Two-layer quantized globals | 320 sequential vs verify logits, exact, finite |
| Folded norms/interleaved rotary leaf tests | exact matched representations |
| Integrated HF-order and official converter layout | 320 sequential/verify logits per arm, 320 matched cross-layout logits; all exact and finite |
| Independent wrong-norm control | 320/320 mismatching finite logits |
| Independent wrong-RoPE control | 192/320 mismatching finite logits |

The integrated test keeps the exact same Q4_K embedding, logits and layer
weights in both arms except for the converter transformation: whole
packed Q/K rows are moved from split-half into interleaved coordinates
and the four learned per-layer norm scales are shifted by one. The final
norm stays unshifted. A sparse but nonzero rotary pair per head limits
attention scores to two nonzero BF16 products, removing unrelated
summation-order differences from the equality test; nonzero rotary
positions and sliding/full attention layers remain exercised. Both
normalization and rotary representation defects change otherwise finite
logits independently. This is a matched layout control, not an independent
Hugging Face runtime execution, broad dense-QK equivalence proof, or real
checkpoint accuracy measurement.

[Raw host, compile and actual-device receipts](muse-glimmer-official-q4k-synthetic.txt)
are from exit-0 runs. The successful device executable SHA-256 is
`dee51dbfec47f2184f372b6243a0754451fa19de9aebe41b0864ea1587716694`.
The Zig runner labels printed diagnostic stderr with `w` and a
`failed command:` reproducer line; its actual exit code and final summary
are success, 27/27 steps and 7/7 passed. None of the three runs opens a model
file. Full model token identity, real checkpoint quality, throughput,
other GPU architectures and DFlash-2 with quantized globals remain
unqualified.
