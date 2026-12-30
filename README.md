# Basalt-Ada-Pinned

**Basalt-Ada-Pinned** is a fork of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), the NVIDIA Ada Lovelace (`sm_89`) fork of [Basalt](https://github.com/jesdga95/basalt). It is tuned for **Mistral 5 Nano (95B-A7B, MXFP4 pack) on Windows** with one 24 GB RTX 40-series card and 64 GB RAM: with `--pin-cap-gib`, (almost) all experts in system RAM are page-locked, which brings decode back to full speed. The current branch, `nemo-v011`, is based on Basalt-Ada v0.11.0-ada.4. All other models and features are unchanged from Basalt-Ada (Qwen, DeepSeek, Gemma, GLM and more, on Linux and Windows x64; OpenAI and Anthropic APIs). The changes below are offered upstream ([KurrynDev13/Basalt-Ada#115](https://github.com/KurrynDev13/Basalt-Ada/issues/115)).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt-Ada web UI while a reply streams" width="720"></p>

## What this fork adds

### `--pin-cap-gib N`: page-lock the experts on Windows

With copies-only expert placement, every expert lives in system RAM and the GPU streams them from there. On Windows, Basalt-Ada page-locks (pins) that RAM only up to a computed cap: the WDDM non-local budget, at most **half the RAM**, less **3 GiB**. On a 64 GB machine that is ~29 GiB, so ~16 GiB of the 44.6 GiB of Mistral 5 Nano experts stay pageable, and decode is ~15 % slower than with every expert pinned.

`--pin-cap-gib N` replaces the computed cap with `N` GiB:

```
basalt serve --model Mistral-5-Nano-Preview-MXFP4.basalt --pin-cap-gib 42
```

Measured with the v0.9 branch on Windows 11, RTX 4090 (24 GB), 64 GB RAM, Mistral 5 Nano 95B-A7B MXFP4, copies-only, 3 repeats per run:

| Pin cap | Decode, code (tok/s) | Decode, prose (tok/s) | 42k-token prompt | Driver events |
|---|---|---|---|---|
| 36 GiB | 105.3 | 105.6 | 9 s | 0 |
| 38 GiB | 105.5 - 110.0 | 108.4 - 110.0 | 9 s | 0 |
| **42 GiB** (all experts pinned) | **116.8 - 119.6** | **120.1 - 121.8** | **8 s** | **0** |

The pin cap does not change how much RAM is free: the experts sit in RAM either way, the cap only decides whether they are pinned. Pick `N` below the "Shared GPU memory" that Task Manager shows for the card (47.9 GB here; 42 GiB pinned showed 43.5 GB used). Past what the driver can back, the start ends right after pinning instead of running slow.

On the v0.11 branch the same cap pins 41.4 GiB of 46.2 GiB of experts; 3 of the 29 layers stay pageable (see `BASALT_TIER_BOUNCE` below). That branch also bounds the given cap by the free VRAM the CUDA runtime reports instead of NVML's figure: NVML could read 0.9 GiB free instead of 15 GiB during the load, which cut the cap to about 8 GiB and nearly halved decode speed.

**On Windows, always set `--pin-cap-gib` with the v0.11 branch.** Without it, the computed cap still follows NVML's figure, which reads too low once the card's expert arena is committed: on the machine above only 6.4 GiB of the experts were pinned in most starts, instead of 28.7 GiB with unmodified Basalt-Ada v0.11.0-ada.4, and decode was 27 % slower than unmodified (4 prompts, 2 starts per build). A value at or above the physical RAM is refused.

### v0.11 branch against unmodified Basalt-Ada v0.11.0-ada.4

Same machine and toolchain, NemoChonk Nano 95B-A7B (a Mistral 5 Nano pack), 256K context, `--spec 4 --ram-reserve-mib 512`. The fork ran with `--pin-cap-gib 42 --commit-check grow`, `BASALT_TIER_BOUNCE=8`, `BASALT_MISTRAL5_EMBED_FILE=1` and `BASALT_MISTRAL5_VISION_STREAM=1`, without `BASALT_MISTRAL5_BUS`:

| Build | Decode (tok/s) | 10k-token prompt (tok/s) | 62k-token prompt (tok/s) | RAM free at the lowest point |
|---|---|---|---|---|
| v0.11.0-ada.4, unmodified | 129 | 4,823 | 9,485 | 5.2 GB |
| **v0.11 branch** | **181 (+40 %)** | **6,603 (+37 %)** | **9,865 (+4 %)** | **6.4 GB** |

Decode is the mean over 8 tasks at low and high reasoning effort, 4 alternating starts per build with 48 texts each (90 % range of the gain: +38 % to +43 %). The loss on 24,576 fixed tokens of 96 short texts was the same (difference -0.0005 nats per token, 90 % range -0.0015 to +0.0004), and with the expert placement frozen, the fork's token scores were identical to the unmodified build's.

### v0.11 branch: faster prompts and decode

Same machine, NemoChonk Nano 95B-A7B (a Mistral 5 Nano pack), 256K context, `--spec 4 --pin-cap-gib 42 --vision dynamic`, `BASALT_MISTRAL5_BUS=4` and `BASALT_MISTRAL5_VISION_STREAM=1` in every row:

| Build | Decode, code (tok/s) | Decode, prose (tok/s) | 256K prompt (tok/s) |
|---|---|---|---|
| v0.10 branch | 185.2 | 156.1 | 6,317 |
| v0.11 branch | 214.7 | 176.4 | 9,000 |
| **v0.11 branch, `BASALT_TIER_BOUNCE=8`** | **233.0** | **184.3** | **9,000** |

The step from v0.10 to v0.11 includes Basalt-Ada's own v0.11 work; only the last row's gain comes from this fork's switch alone.

The table was measured on the v0.11.0-ada.1 base. The v0.11.0-ada.3 base ran at the same speed within the run-to-run spread (4 alternating starts per build, both with `BASALT_TIER_BOUNCE=8` and `--ram-reserve-mib 1024`): 227.2 against 231.8 tok/s for code, 184.7 against 186.6 for prose, 9,006 against 8,971 for a 242k-token prompt. The v0.11.0-ada.4 base, measured the same way against the ada.3 base, kept the decode speed (233.0 against 231.5 tok/s for code, 188.6 against 188.2 for prose), read a 242k-token prompt at 9,362 against 8,998 tok/s, and cut the wait for the first text of short prompts: 661 against 1,593 ms at about 400 tokens, 930 against 1,672 ms at 1,900, 1,792 against 1,843 ms at 4,000.

**`BASALT_TIER_BOUNCE=N`** (environment variable, off by default): layers whose experts could not be page-locked otherwise keep the VRAM copies they got at the start. With `N` small page-locked buffers, their copies follow the experts in use, as in the pinned layers.

A private set of 8 coding tasks and 4 calculation questions, 8 runs per build, solved 7.75 tasks on both branches and 3.75 (v0.11) against 4.00 (v0.10) questions on average; a run took 13.8 instead of 16.5 minutes. On the v0.11.0-ada.3 base it was 7.50 tasks and 4.00 questions, on the v0.11.0-ada.4 base 7.50 and 3.94 (16 runs), differences within the spread.

### Faster decode with experts in RAM (from the v0.10 branch on)

About 80 % of the inputs to an expert's down projection are zero. The down weights are now laid out by column, so the CPU and the GPU skip the zero columns while decoding. This ports upstream Basalt work to `sm_89` and AVX2: [#3827](https://github.com/jesdga95/basalt/pull/3827) by 7catdev, [#3949](https://github.com/jesdga95/basalt/pull/3949) by Giveen and [#4104](https://github.com/jesdga95/basalt/pull/4104) by Andreas. It is on by default for Mistral 5 Nano MXFP4 packs. Basalt-Ada v0.11 has it too, so the v0.11 branch uses that version.

Same machine as above (Ryzen 7 5800X3D, DDR4-3600), 256K context, `--spec 4 --pin-cap-gib 42`, 4 alternating runs per build with 3 repeats each:

| Build | Decode, code (tok/s) | Decode, prose (tok/s) | 242k-token prompt (tok/s) |
|---|---|---|---|
| before | 147.6 | 128.0 | 6,252 |
| **sparse down projection** | **177.4 (+20 %)** | **151.5 (+18 %)** | 6,296 |

A private set of 8 coding tasks and 4 calculation questions, 8 runs per build at 64K context, showed no quality loss: 7.75 against 7.88 tasks and 4.00 against 3.75 questions solved on average.

### Also in this fork

- **`--expert-homes auto|keep` (v0.9 and v0.10 branches only):** `keep` makes the main card hold fixed expert homes instead of copies only. The KV pool's pages are held before homes are placed, the homes are sized for the smallest prompt chunk, and a long prompt can borrow the copies beside the homes. `auto` (the default) is unchanged upstream behaviour.
- **`BASALT_MISTRAL5_BUS=N` (from the v0.10 branch on, experimental, off by default):** the card reads one of every `N` missing experts itself over PCIe while the CPU computes the rest, an idea from NInfer. `N=4` made no measurable difference here (+0.5 %) and `N=2` was 3 % slower; a machine with slower RAM or a weaker CPU may differ. It needs every expert in RAM: with experts left in the file, it could compute with the wrong expert's weights. The v0.11 branch now switches it off there with a log line; the v0.10 branch does not, so leave it off there unless every expert is in RAM.
- **`BASALT_MISTRAL5_VISION_STREAM=1` (v0.11 branch):** the image encoder keeps two layers in page-locked RAM (0.27 GiB instead of 3.1 GiB) and reads the others from the pack per picture, so `--vision dynamic` does not push experts out of a 64 GB machine's RAM. Without it, the encoder streams only when RAM is already short before the experts load.
- **`BASALT_MISTRAL5_EMBED_FILE=1` (v0.11 branch, off by default):** the token embedding table (1.5 GiB) stays in the pack file instead of page-locked RAM; only 0.23 GiB stay pinned, for the drafter's rows and the staging. Measured on the machine above with `--ram-reserve-mib 512`, 2 alternating starts per setting: 1.2 - 1.4 GiB more RAM free at the lowest point, decode at 99 % and reading a 242k-token prompt at 100 % of the speed without it, and the same loss on 14,336 fixed tokens (difference -0.00003 nats per token). With only 52 GiB free before the start, it kept all experts in RAM and wrote code at 217 - 231 tok/s; without it, 103 experts per layer moved to the card and the speed fell to 123 - 125 tok/s. It has no effect with tensor parallelism or `--draft-vocab none`.
- **`BASALT_TIER_HEAT=FILE` (v0.11 branch, experimental, off by default):** keeps count of the experts in use across runs, so the next start fills its VRAM copies with the most used ones. Which experts sit on the card can change the output slightly.
- **CPU pool log (from the v0.10 branch on):** a regular log line with the experts per layer visit, the pool's read rate and its share of the decode time. The v0.11 branch writes it only with `BASALT_MISTRAL5_STATS=1` in the environment (off by default).
- **Start-up logs** for the expert placement, pinned against pageable RAM, the tier plan and VRAM along the start.
- **No `--vram-reserve-mib` workaround needed** for Mistral 5 Nano in copies-only mode: the KV cache and long prompts take their room by lending copies.
- **Windows commit limit (from v0.10 on):** v0.10 counts the commit charge as available RAM, and Windows also charges VRAM to it, so a 95B model on 64 GB RAM needs about 80 GB of commit. With a small system-managed page file the load stops before Windows grows the file. `--commit-check grow` counts what the page files can still grow by, up to their maximum and the disk's free space; `strict` is the v0.10 reading, `off` reads physical RAM only. On the v0.11 branch `strict` is the default again, as in Basalt-Ada, so add `--commit-check grow` yourself; on the v0.10 branch `grow` is the default. v0.11 loads without it, but plans with the commit that is free at that moment: with 55 GB free here, unmodified v0.11.0-ada.1 kept 20 - 24 % of the experts on the card instead of 35 % with `grow`; with 62 GB free there was no difference. A fixed page file (e.g. 32 - 64 GB) also avoids the stop.

### Branches

| Branch | Base | State |
|---|---|---|
| [`nemo-v011`](https://github.com/endursa/Basalt-Ada-Pinned/tree/nemo-v011) | v0.11.0-ada.4 | current, in daily use; the CPU tests built for Mistral 5 and the converter tests passed, server tests (before the last changes to the engine): 2854 passed, 6 failed; one stress check of `mistral5_sdsa_parity` is slightly over its limit (3.07e-2, limit 3.0e-2) |
| [`ada-expert-placement-v010`](https://github.com/endursa/Basalt-Ada-Pinned/tree/ada-expert-placement-v010) | v0.10.0-ada.2 | previous; CPU tests: 180 passed, 1 skipped |
| [`ada-expert-placement`](https://github.com/endursa/Basalt-Ada-Pinned/tree/ada-expert-placement) | v0.9.0-ada.2 | older; without the sparse down projection |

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
git clone -b nemo-v011 https://github.com/endursa/Basalt-Ada-Pinned && cd Basalt-Ada-Pinned
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=mistral5
cmake --build build
bin/basalt doctor                       # names each missing piece (driver, GPU, cuBLAS, Python packages) with its fix
```

`-DBASALT_MODELS=all` builds every model. Download the Mistral 5 Nano pack ([details](docs/models/mistral5.md)) and serve
it with the experts pinned:

```sh
uv tool run --from huggingface-hub hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
bin/basalt serve --model models/Mistral-5-Nano-Preview-MXFP4.basalt --alias nano --max-context 65536 --pin-cap-gib 42 --commit-check grow
```

On 64 GB RAM, set `BASALT_TIER_BOUNCE=8` in the environment first (`set BASALT_TIER_BOUNCE=8` in the Windows command prompt). If the start log does not show `RAM 512, file 0` in its `expert homes` line, too little RAM was free for the fast placement: close other programs or add `--ram-reserve-mib 1024` (default 2048), which lets the start plan with 1 GiB more but also makes the server react to short RAM later.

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
