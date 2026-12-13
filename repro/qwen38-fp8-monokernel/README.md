# Qwen3.8-Flash-Next-FP8 with the TokenSpeed decode monokernel on MI355X

This branch lets `Qwen/Qwen3.8-Flash-Next-FP8` run TokenSpeed's Qwen4-Exp decode
monokernel (`--decode-monokernel`) on AMD Instinct MI355X (gfx950). It also gives the
regular serving path a Gluon kernel for the checkpoint's FP8 experts. On InferenceX's
AgentX agentic-coding benchmark (one GPU, TP1, MTP), the result beats the SGLang
reference run on both dashboard axes at concurrency 1, 2, 4 and 8.

The branch is TokenSpeed nightly `20261130` (upstream commit `60509dc6a`) plus four
commits. The release
[`qwen38-fp8-monokernel-mk4`](https://github.com/chunfangamd/tokenspeed/releases/tag/qwen38-fp8-monokernel-mk4)
holds the exact wheels that produced the numbers below.

## Results

60-minute AgentX profiles of InferenceX config `qwen3.8next-fp8-mi355x-tokenspeed-agentic-mtp`
on one MI355X. Interactivity is 1 / P90 full-response inter-token latency; throughput is
total token throughput per GPU. SGLang is InferenceX run
[47747832097, attempt 2](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47747832097/attempts/2)
on the same model and hardware.

| Concurrency | Batch cap | TokenSpeed (tok/s/user, tok/s/GPU) | SGLang (tok/s/user, tok/s/GPU) | Interactivity | Throughput |
| --- | --- | --- | --- | --- | --- |
| 1 | 2 | 230.9, 14,787 | 211.4, 13,583 | +9.2% | +8.9% |
| 2 | 4 | 217.9, 17,969 | 177.9, 15,421 | +22.4% | +16.5% |
| 4 | 4 | 173.6, 23,117 | 163.4, 19,970 | +6.2% | +15.8% |
| 8 | 16 | 137.7, 39,330 | 111.1, 37,342 | +24.0% | +5.3% |

Every TokenSpeed point is on or above SGLang's interactivity/throughput curve.
[`results.json`](results.json) has the TTFT and ITL figures for both engines; `python3
compare.py` prints this table against the live InferenceX data.

Accuracy is unchanged. On GSM8K (first 400 test questions, zero-shot, greedy, thinking off),
unmodified TokenSpeed scores 389/400 and this build also scores 389/400. The MTP
acceptance length is about 3.42 with the monokernel, against 3.41 unmodified.

## What changed

The model quantizes only its routed experts, as 128 x 128 block FP8, with an
intermediate size of 640. Before these changes the decode monokernel rejected FP8
experts. The Gluon FP8 MoE also required sizes that are multiples of 512, so the regular
path fell back to the portable Triton MoE.

1. `perf(gfx950): run 128-aligned block-FP8 MoE experts on Gluon exact MFMA`. Experts
   aligned to the scale block take the exact-MFMA stage-1/stage-2 kernels, with their FP8
   weights packed in place into 512-byte N16/K32 tiles for contiguous direct-to-LDS loads.
   On the regular path this made decode about 1.8x faster and the prefill MoE about 2.3x
   faster.
2. `feat(qwen4-exp): decode monokernel for block-FP8 routed experts`. The monokernel's
   expert stages load FP8 tiles, convert them to BF16 for the MFMA and scale each
   128-wide K block by its inverse scale. The BF16 shared expert's down projection runs
   as one GEMV.
3. `feat(qwen4-exp): cap the rows a decode monokernel launch serves`. With
   `TOKENSPEED_QWEN4_EXP_MONOKERNEL_MAX_ROWS=4`, one request's MTP verify (4 rows) and
   draft steps take the monokernel. Two or more requests take the regular path, whose
   expert-grouped MoE loads each expert once for all rows.
4. `dev: env-gated monokernel trace dump`. This is a debugging aid that does nothing
   unless `TOKENSPEED_MK_TRACE_DIR` is set. It is here only so the branch matches the
   wheels, and it is not proposed upstream.

[Compare with upstream](https://github.com/chunfangamd/tokenspeed/compare/60509dc6a...qwen38-fp8-monokernel-20261130).

## Reproduce

### Wheels

The three patched wheels are the `20261130` nightly wheels with this branch's package
sources and a `+mk4` local version. The engine wheel is the unmodified nightly.

| Package | URL | sha256 |
| --- | --- | --- |
| tokenspeed | [tokenspeed-0.1.1.post20261130+mk4](https://github.com/chunfangamd/tokenspeed/releases/download/qwen38-fp8-monokernel-mk4/tokenspeed-0.1.1.post20261130%2Bmk4-py3-none-any.whl) | `26c3a519698b06c3c3eafd1e5b1082d25566435fad5a6142128ee9072ca17dd2` |
| tokenspeed-kernel | [tokenspeed_kernel-0.1.5.post20261130+mk4](https://github.com/chunfangamd/tokenspeed/releases/download/qwen38-fp8-monokernel-mk4/tokenspeed_kernel-0.1.5.post20261130%2Bmk4-cp312-cp312-manylinux_2_28_x86_64.whl) | `ca41c16d834c2187034eccd2bf911f15e0b5fa2676a3992380209d495090d8d6` |
| tokenspeed-kernel-amd | [tokenspeed_kernel_amd-0.1.4.post20261130+mk4](https://github.com/chunfangamd/tokenspeed/releases/download/qwen38-fp8-monokernel-mk4/tokenspeed_kernel_amd-0.1.4.post20261130%2Bmk4-py3-none-any.whl) | `82bd8bbaf22109618908d20f18ae1e6b82aad1572bb7cf8754fb8f7b9d7a7b7e` |
| tokenspeed-engine | [tokenspeed_engine-0.1.1.post20261130](https://github.com/lightseekorg/whl/releases/download/tokenspeed-engine-v0.1.1.post20261130/tokenspeed_engine-0.1.1.post20261130-cp312-abi3-manylinux_2_28_x86_64.whl) | `d92c2bbd89b7536afaae7c3ec6ab9b659a1ddfdbd76ef111962444a5a79a7c36` |

They install into the runner image InferenceX uses,
`lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.14.0-gfx950@sha256:25949b7a6306e9fbc0165091cc67d9bded9965ed1d664b55f9966e7df0b05e51`,
alongside `tokenspeed-scheduler==0.1.58` and `tokenspeed-smg==1.16.0.post20261121`.

### With InferenceX

[`inferencex-recipe.patch`](inferencex-recipe.patch) points InferenceX's FP8 TokenSpeed
AgentX recipe at these wheels and turns on the monokernel for concurrency 1 to 8, with
batch caps 2, 4, 4 and 16. It applies to the branch of
[InferenceX PR #5452](https://github.com/SemiAnalysisAI/InferenceX/pull/5452), which adds
that recipe. With access to InferenceX's CI, push the patched branch and dispatch the
benchmark on it:

```bash
git clone -b chang/qwen3.8-flash-fp8-mi355x-tokenspeed-agentic https://github.com/SemiAnalysisAI/InferenceX.git
cd InferenceX
git switch -c qwen3.8-fp8-tokenspeed-monokernel-repro
git am /path/to/inferencex-recipe.patch
git push -u origin qwen3.8-fp8-tokenspeed-monokernel-repro
gh workflow run e2e-tests.yml --repo SemiAnalysisAI/InferenceX \
  --ref qwen3.8-fp8-tokenspeed-monokernel-repro \
  -f generate-cli-command="test-config --config-keys qwen3.8next-fp8-mi355x-tokenspeed-agentic-mtp --config-files configs/amd-master.yaml" \
  -f test-name="qwen3.8 fp8 tokenspeed monokernel repro"
```

Then score the run's result files with `python3 compare.py RESULT.json ...`. Compare
60-minute profiles only. The 20-minute `agentx-fast` profile replays shorter sessions and
shifts both metrics: at concurrency 8 this build reads 10% higher interactivity and 13%
lower throughput on it. The run also covers concurrency 20 to 108. Those points use the
regular path, so change 1 affects them too, but this build has not been measured there.

### By hand on one MI355X

This checks accuracy and serving without the benchmark harness. The AgentX numbers need
the InferenceX run above.

```bash
git clone -b qwen38-fp8-monokernel-20261130 https://github.com/chunfangamd/tokenspeed.git
docker run -it --rm --network host --ipc host --shm-size 32g \
  --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -e HF_TOKEN \
  -v "$PWD/tokenspeed/repro/qwen38-fp8-monokernel:/repro" -w /repro \
  lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.14.0-gfx950@sha256:25949b7a6306e9fbc0165091cc67d9bded9965ed1d664b55f9966e7df0b05e51 bash

# Inside the container. Drop --break-system-packages if pip does not know it.
R=https://github.com/chunfangamd/tokenspeed/releases/download/qwen38-fp8-monokernel-mk4
python3 -m pip install --break-system-packages --upgrade --upgrade-strategy only-if-needed \
  --index-url https://pypi.org/simple \
  "$R/tokenspeed-0.1.1.post20261130%2Bmk4-py3-none-any.whl#sha256=26c3a519698b06c3c3eafd1e5b1082d25566435fad5a6142128ee9072ca17dd2" \
  "$R/tokenspeed_kernel-0.1.5.post20261130%2Bmk4-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=ca41c16d834c2187034eccd2bf911f15e0b5fa2676a3992380209d495090d8d6" \
  "$R/tokenspeed_kernel_amd-0.1.4.post20261130%2Bmk4-py3-none-any.whl#sha256=82bd8bbaf22109618908d20f18ae1e6b82aad1572bb7cf8754fb8f7b9d7a7b7e" \
  "https://github.com/lightseekorg/whl/releases/download/tokenspeed-engine-v0.1.1.post20261130/tokenspeed_engine-0.1.1.post20261130-cp312-abi3-manylinux_2_28_x86_64.whl#sha256=d92c2bbd89b7536afaae7c3ec6ab9b659a1ddfdbd76ef111962444a5a79a7c36" \
  tokenspeed-scheduler==0.1.58 tokenspeed-smg==1.16.0.post20261121

bash serve.sh 0 8000 > serve.log 2>&1 &   # GPU 0, port 8000, concurrency-1 settings
# Wait until serve.log prints "ts serve ready" (weights, graph capture, first compiles).
python3 gsm8k.py --port 8000              # expect about 389/400
```

[`serve.sh`](serve.sh) uses the recipe's engine arguments, except that it samples
greedily and leaves out the recipe's DRAM KV store.

## Known issues

- With the default `MAX_ROWS` of 8, two requests can share one monokernel launch. In
  that mode one run hit a GPU memory fault (`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`)
  during the warmup burst at concurrency 4 with batch cap 2. It did not reproduce in a
  rerun or in synthetic tests. `MAX_ROWS=4`, as used above, keeps two-request batches off
  the monokernel.
- The branch is based on the 30 November nightly. Upstream has moved since, so the
  versions proposed upstream are rebased and will differ in detail.

## License

TokenSpeed is MIT-licensed, and these changes are under the same license.
