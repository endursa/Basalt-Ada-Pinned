# Basalt-Ada-Pinned

**Basalt-Ada-Pinned** is a fork of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), the NVIDIA Ada Lovelace (`sm_89`) fork of [Basalt](https://github.com/jesdga95/basalt). It is tuned for **Mistral 5 Nano (95B-A7B, MXFP4 pack) on Windows** with one 24 GB RTX 40-series card and 64 GB RAM. The current branch, `nemo-v012`, is based on Basalt-Ada v0.12.0-ada.2 and runs the model with up to 1M tokens of context. The other models of Basalt-Ada still build (Qwen, DeepSeek, Gemma, GLM and more, on Linux and Windows x64; OpenAI and Anthropic APIs), but this branch has only been measured with Mistral 5 Nano; see [other models](#other-models-on-this-branch). The fork's changes are discussed upstream in [KurrynDev13/Basalt-Ada#115](https://github.com/KurrynDev13/Basalt-Ada/issues/115).

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt-Ada web UI while a reply streams" width="720"></p>

## What this fork adds

Basalt-Ada v0.12 page-locks the experts in RAM by itself, which was the main reason for the earlier branches. What is left is small:

- **`BASALT_MISTRAL5_EMBED_FILE=1`** (environment variable, off by default): the token embedding table (1.5 GiB) stays in the pack file instead of page-locked RAM; about 0.24 GiB stay pinned, for the drafter's rows and the staging. It needs the drafter's default vocabulary and has no effect with tensor parallelism.
- **`BASALT_MISTRAL5_VISION_STREAM=1`** (environment variable, off by default): the image encoder keeps two layers in page-locked RAM instead of all its weights (3.1 GiB) and reads the others from the pack per picture, so `--vision dynamic` does not push experts out of a 64 GB machine's RAM.
- **FP8 tensor cores for long prompts:** v0.12 reads MXFP8 weights on RTX 40 cards through FP16, which is more exact but slower. This branch goes back to the FP8 path that v0.11 used. In a kernel benchmark that is 200 instead of 120 TOP/s.
- **AVX2 CPU kernel:** the sparse down projection for several tokens at once reads shared weights once and keeps its sums in registers, and the CPU threads get smaller pieces of work. The results are bit-identical; the kernel alone is 1.6 - 3.0x faster for 2 and 4 tokens and about 5 % faster for one.
- **62 MiB less VRAM** while reading prompts: a buffer only RTX 50 cards use is no longer allocated.
- **Eight fixes from upstream Basalt** made after v0.12: failed expert copies are no longer used, the RAM guard frees file views before it drops work, and the order of expert completion signals is guaranteed (among them [#4097](https://github.com/jesdga95/basalt/pull/4097), [#5318](https://github.com/jesdga95/basalt/pull/5318) and [#5398](https://github.com/jesdga95/basalt/pull/5398)).

## Measurements

Windows 11, RTX 4090 (24 GB), Ryzen 7 5800X3D, 64 GB DDR4-3600, NemoChonk Nano 95B-A7B (a Mistral 5 Nano pack, MXFP4), `--spec 4 --ram-reserve-mib 512 --vision dynamic`.

### Against unmodified v0.12.0-ada.2 and the v0.11 branch

256K context. The two v0.12 builds were measured in separate sessions, each in alternation with the v0.11 branch (2 starts per build for the unmodified one, 4 for this branch), so compare them through the percentages:

| Build | Decode (tok/s) | 10k-token prompt (tok/s) | 62k-token prompt (tok/s) | Start | RAM free at the lowest point |
|---|---|---|---|---|---|
| v0.12.0-ada.2, unmodified | 180 (-2 % against v0.11 branch) | 6,248 (+3 %) | 8,232 (-17 %) | 23 s | **10.7 GiB** |
| v0.11 branch | 185 | 5,992 | 9,895 | 31 s | 5.9 GiB |
| **v0.12 branch** | **186 (+1 %)** | **6,582 (+10 %)** | **9,623 (-3 %)** | **21 s** | 5.6 GiB |

- The decode differences are within the run-to-run spread. The clear gain over unmodified v0.12 is in long prompts, and it comes from the FP8 path.
- **Unmodified v0.12 leaves about 5 GiB more RAM free.** It keeps 100 of the 512 experts per layer on the card only, while this branch holds all 512 in RAM and uses the card for copies. If RAM is short on your machine, try unmodified Basalt-Ada first.
- This branch page-locks 28 of the 29 layers (44.6 GiB) without any option; the v0.11 branch reached 41.4 GiB with `--pin-cap-gib 42`.
- A 242k-token prompt is read about 4 % slower than on the v0.11 branch (8,850 against 9,230 tok/s). The cause is not known yet.

**Quality** against the v0.11 branch: the loss on 96 short texts differs by -0.0003 nats per token (90 % range -0.0009 to +0.0003), on 8 different 62k-token texts by -0.00015 (upper end of the 90 % range +0.0020).

The table was measured before the last fixes of this branch. The current state was compared with that build again (3 starts each): 190 against 191 tok/s decode, 9,879 against 9,877 tok/s for 62k-token prompts, loss +0.0001 nats per token (90 % range -0.0008 to +0.0010).

### 1M context

With `--max-context 1048576` the same server also handles short chats: decode of short texts stays at 187 tok/s, because the KV cache only grows with the conversation. Passphrases hidden in non-repeating text:

| Prompt | Passphrases found | Reading (tok/s) |
|---|---|---|
| 242k tokens | 9 of 9 | 8,820 |
| 520k tokens | 3 of 3 | 8,426 |
| 900k tokens | 3 of 3 | 7,873 |

Decode slows down as the context fills the card: follow-up answers of 479 to 1,479 tokens were written at 129 - 142 tok/s with 520k tokens of context and at 117 - 140 tok/s with 900k (3 runs each). The first few dozen tokens right after such a long prompt are slower, until the card holds its expert copies again. In the same run 6 of 6 picture questions and 9 of 9 tool calls were right.

### RAM on a 64 GB machine

The served 1M profile with both switches and the default conversation cache, from the latest run:

| | GiB |
|---|---|
| Free before the start | 52.3 |
| Engine, peak | 48.9 |
| Other programs at the lowest point | 5.3 |
| **Free at the lowest point** | **2.95** |

Nothing failed, but that is below the 3.8 GiB at which the server's RAM guard starts to act. Close what you do not need before the start; with about 1 GiB less in the background, 4.0 GiB stayed free.

## Coming from the v0.11 branch

These are not in the v0.12 branch, so remove them from your start command and environment: `--pin-cap-gib`, `--commit-check`, `BASALT_TIER_BOUNCE`, `BASALT_MISTRAL5_BUS`, `BASALT_TIER_HEAT` and `BASALT_MISTRAL5_STATS`. Basalt-Ada v0.12 pins more on its own than the old cap allowed. Only the two switches above remain. A page file of 32 - 64 GB is still a good idea, because Windows counts pinned RAM and VRAM against its commit limit.

## Other models on this branch

The FP8 path sits in code that Qwen4, Gemma 4 and Inkling 2 packs with MXFP8 weights use too, and their quality has not been measured with it. For those models, use unmodified Basalt-Ada v0.12 or measure first.

Test state: all 258 CPU tests of a build with five model families passed. Five GPU tests fail: `mmvq_mx_parity` exceeds two tight limits for MXFP8 because of the FP8 path (3.4e-5 and 5.0e-5, limits 4.9e-6 and 2.3e-6); `qsa_prompt_union_parity`, `hc8_parity`, `prefill_hc_up_mix_test` and `prefill_bf16_proj_test` test Qwen kernels this fork did not write, and have not been compared with unmodified v0.12 yet.

## Branches

| Branch | Base | State |
|---|---|---|
| [`nemo-v012`](https://github.com/endursa/Basalt-Ada-Pinned/tree/nemo-v012) | v0.12.0-ada.2 | current, in daily use |
| [`nemo-v011`](https://github.com/endursa/Basalt-Ada-Pinned/tree/nemo-v011) | v0.11.0-ada.4 | previous; its README describes `--pin-cap-gib` and the other switches |
| [`ada-expert-placement-v010`](https://github.com/endursa/Basalt-Ada-Pinned/tree/ada-expert-placement-v010) | v0.10.0-ada.2 | older; leave `BASALT_MISTRAL5_BUS` off there unless every expert is in RAM |
| [`ada-expert-placement`](https://github.com/endursa/Basalt-Ada-Pinned/tree/ada-expert-placement) | v0.9.0-ada.2 | older |

## What Basalt-Ada adds over Basalt

- **Native `sm_89` CUDA kernels:** `hc_fused` `cp.async` fast paths, NVFP4/MXFP8/MMQ prefill, wide `Q8_0`/`Q6_K`/`Q5_K`/`Q4_K` decode, `Q6_K` AVX2 CPU offload, and `Q4_1`/`Q4_0` PLE table decode.
- **Hybrid `k8v4` paged KV streaming:** `--kv k8v4 --kv-resident` to fit long context on 8 GB to 16 GB cards.
- **MTP expert LRU cache:** RAM-backed MTP experts with a hot VRAM LRU cache on `<= 16 GiB` GPUs.
- **Memory trim (`POST /v1/trim` & `TRIM`):** Working-set and conversation trim command plus trim-before-stop grace window at RAM critical on Windows.
- **Legacy pack backfill (`--legacy-pack`) & converter guards:** `tools/convert/convert.py --legacy-pack`, `--compat-bf16` Q8_0 projections, `--ignore-meta`, and `dflash2/data` compatibility.

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series) ([platforms](docs/platforms.md)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Build on Windows from a "x64 Native Tools" prompt of Visual Studio 2022+ with the CUDA 13 toolkit (on Linux the same
commands work with GCC 13+ and Ninja):

```sh
git clone -b nemo-v012 https://github.com/endursa/Basalt-Ada-Pinned && cd Basalt-Ada-Pinned
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=mistral5
cmake --build build
bin/basalt doctor                       # names each missing piece (driver, GPU, cuBLAS, Python packages) with its fix
```

`-DBASALT_MODELS=all` builds every model. Download the Mistral 5 Nano pack ([details](docs/models/mistral5.md)) and serve
it:

```sh
uv tool run --from huggingface-hub hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
bin/basalt serve --model models/Mistral-5-Nano-Preview-MXFP4.basalt --alias nano --max-context 262144 --spec 4 --vision dynamic --ram-reserve-mib 512
```

On 64 GB RAM, set both switches in the environment first. In PowerShell:

```powershell
$env:BASALT_MISTRAL5_EMBED_FILE = "1"; $env:BASALT_MISTRAL5_VISION_STREAM = "1"
```

If the start log does not show `RAM 512, file 0` in its `expert homes` line, too little RAM was free for the fast placement: close other programs and start again. `--ram-reserve-mib 512` (default 2048) lets the start plan with more of the RAM, but also makes the server react to short RAM later. For 1M context use `--max-context 1048576`.

The console logs `loaded` when the weights are ready (`http://127.0.0.1:8080/health`). The server speaks the OpenAI API
at `http://127.0.0.1:8080/v1` and the Anthropic API at `/v1/messages`; its reference is at `/docs`. See
[configuration](docs/configuration/index.md) for config files, other models and multi-GPU setups.

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints; supported for DeepSeek-V4.1-Flash (single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`, with lower KLD at matched size) and Qwen4-35B-A3B (single GPU), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Upstream:** [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo (`jesdga95`) and [contributors](https://github.com/jesdga95/basalt/graphs/contributors).
- **Basalt-Ada contributors:** [KurrynDev13](https://github.com/KurrynDev13), [BenjaminBilbro](https://github.com/BenjaminBilbro), [briancappello](https://github.com/briancappello), [dunkman](https://github.com/dunkman), [akodoreign](https://github.com/akodoreign), [damien1141](https://github.com/damien1141), [chenwenqing550-source](https://github.com/chenwenqing550-source), [yusrmuttaqien](https://github.com/yusrmuttaqien), [raph559](https://github.com/raph559), and [BrilZliaN](https://github.com/BrilZliaN).
- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **LPTune:** [LatentPort/latentport](https://github.com/LatentPort/latentport) (Apache-2.0),
  adapters [LPTune-Qwen4-35b-Efficient](https://huggingface.co/latentport/LPTune-Qwen4-35b-Efficient)
  and [LPTune-Qwen3.8-27b-Efficient](https://huggingface.co/latentport/LPTune-Qwen3.8-27b-Efficient).

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
