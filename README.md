**Ports to other hardware, including macOS, are available; see the [wiki](https://github.com/kazuho/citron/wiki).**

> **Branches of this fork.** Both follow upstream `main` and run on RDNA3 and RDNA4.
>
> | Branch | Contents | Use it for |
> | --- | --- | --- |
> | [`community`](https://github.com/gdexkarma/citron/tree/community) (default) | everything in `rdna4`, plus the fork's own features: `--kv-cache` (q8, k8v4, q4), `--heretic` and `--heretic-mode`, `--ban-tokens`, `tools/merge-lora`, DFlash2 at 128K on a 16 GB card | everyday use on an RX 9070 XT |
> | [`rdna4`](https://github.com/gdexkarma/citron/tree/rdna4) | upstream `main` with the RDNA4 cooperative-matrix layout fix only (plus `--alias`, and `--prefill-batch` with `--listen`) | staying close to upstream |
>
> If an option in this README is missing from your build, you are probably on `rdna4`: check with `git branch --show-current` and switch with `git checkout community`. Report problems with the fork at [gdexkarma/citron/issues](https://github.com/gdexkarma/citron/issues), not upstream.

# Citron

Citron is a Ruby inference engine designed for long contexts and agentic work on a single Radeon RX 7900 XTX. It targets Qwen4-35B-A3B in the GSQ-RCO-IQ3_XXS quantization and defaults to a **256K-token context** (262,144 tokens shared by the prompt and response). Other RDNA3 cards are supported, provided that they have enough memory.

At commit `595609a`, Citron achieved the following throughput (tokens/s) with 65,024-token prompts in its default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,568.3 | 178.02 | 4,565.9 | 232.34 |
| Python | 4,571.2 | 170.48 | 4,567.3 | 304.16 |

[Benchmark details, near-full-window results, comparisons with llama.cpp and Strata, and reproduction commands](benchmark.md)

## RDNA4 (RX 9070 XT) support

This fork also runs on RDNA4. RDNA4 lays out cooperative-matrix fragments differently from RDNA3: an A or B fragment holds 8 k values per lane instead of 16 repeated ones, and accumulator element `e` of lane `n` holds row `e+8*(n/16)` instead of `2*e+n/16`. Kernels that fill or read fragments by element therefore produce wrong results on RDNA4 if they assume the RDNA3 layout, without any error. [`shaders/wmma_layout.glsl`](shaders/wmma_layout.glsl) describes both layouts. Specialization constant 7 selects one when each pipeline is built, so the RDNA3 code is unchanged. [`diagnostics/coopmat-layout`](diagnostics/coopmat-layout) measures the layout on the installed GPU.

Citron picks the layout from the device name. Set `CITRON_WMMA=gfx11` or `CITRON_WMMA=gfx12` to override it.

Measured on one RX 9070 XT 16 GB (RADV, Mesa 26.2.4), IQ3_XXS, no drafter, greedy:

| Test | Result |
| --- | --- |
| 21,098-token report, three factual questions | correct with the RDNA4 layout; with the RDNA3 layout the model reads the prompt as noise |
| Prefill, 21,098 tokens | 3,717 tok/s (RDNA3 layout on the same card: 3,832, wrong output) |
| Decode | 166–171 tok/s |
| Peak VRAM, `--context-size 65536` | 15.5 GB of 16.3, no spill to system memory after load |
| Peak VRAM, `--context-size 98304` | 15.9 GB, no spill after load |
| `--context-size 131072` | does not fit: spills to system memory and decode drops to 46 tok/s |

While loading, the driver briefly places about 3 GB in system memory for the upload staging buffer; it is released before the first token. With `--listen` this happens on the first request, when the graph is built.

#### 128K on a 16 GB card

For this model, Citron's automatic prompt batch is 4,096 once the context reaches 32K. That scratch space is what pushes 128K past 16 GB. `--prefill-batch` now also works with `--listen`, and `--prefill-batch 512` fits 128K:

| Setup (RX 9070 XT, IQ3_XXS) | VRAM in use | Prefill | Decode |
| --- | ---: | ---: | ---: |
| 128K, `--prefill-batch 512`, 108,734-token prompt (three codes at start, middle and end, all found) | 15.9 GB | 3,216 tok/s | 165 tok/s |
| 80K, `--prefill-batch 512`, DFlash2 Q8, 70,084-token prompt | 15.9 GB | 3,702 tok/s | 287 tok/s |
| 80K with DFlash2, short prompts | 15.9 GB | — | 373 code / 174 Portuguese prose |

#### Faster long prompts: IQ experts on matrix cores from batch 1024

Routed IQ2/IQ3 experts use the cooperative-matrix (WMMA) kernel only when the prompt batch is at least 4,096, a threshold tuned on RDNA3. On RDNA4 it pays off from 1,024. `--wide-wmma-batch` (env `CITRON_WIDE_WMMA_BATCH`) sets the threshold (default 4096). With `--wide-wmma-batch 1024 --prefill-batch 2048`, 128K still fits and uses less VRAM than batch 512:

| RX 9070 XT, IQ3_XXS | batch 512 | batch 2048, WMMA experts |
|---|---:|---:|
| Prefill, 23K-token prompt (CLI) | 3,795 tok/s | 4,320 tok/s |
| Prefill, 105K-token prompt (server, 128K context) | 3,640 tok/s | 4,120 tok/s |
| Device arenas | 14.93 GiB | 14.80 GiB |
| KL to llama.cpp, 84 teacher-forced tokens after a 23.7K prompt | 0.0164 | 0.0230 |
| Top-1 agreement with llama.cpp | 92.9% | 96.4% |

The WMMA kernel feeds FP16 activations where the integer path, like llama.cpp, uses Q8. Different Citron settings differ from each other by 0.012–0.019, so the KL gap is within that spread. DFlash2 with `--kv-cache k8v4` also fits 128K at batch 2048 (15.75 GB VRAM, 451 MB GTT, 182 tok/s on prose after a 105K prompt).

#### DFlash2 at 128K: `--kv-cache q4`

The Qwen4 attention cache is Q8 by default (1.36 GB at 128K). `--kv-cache q4` stores K and V as 4-bit codes, using the same 32-channel FP16 scales, and `k8v4` keeps K in Q8. Q4 takes 720 MB, and that leaves room for DFlash2 at 128K on a 16 GB card:

| 128K, RX 9070 XT | Q8, no draft | Q4 + DFlash2 |
|---|---|---|
| VRAM | 15.88 GB | 15.83 GB |
| Three codes recalled from a 107K-token prompt | 3/3 | 3/3 |
| Prompt | 3,590 tok/s | 3,580 tok/s |
| Decode, coding tasks | 170 tok/s | 300–320 tok/s |
| Coding tasks passed | 84–86/96 | 76–83/96 |

Q4 costs about five coding tasks in 96.

DFlash2 with the Q8 cache at 80K hung the GPU three times in about 160 requests: a ring timeout, with no page fault. Each hang raised Vulkan error -4 in `DraftGraph#lattice`. The code from before this change hung as well. Q4 at 128K ran about 400 requests without a hang. The cause is still unknown.

#### LoRA adapters

Citron does not apply LoRA adapters at run time. `tools/merge-lora` bakes a llama.cpp LoRA GGUF into the weights. Each adapted tensor keeps its quantization type, so the merged model has the same size and fits in the same context. See [tools/merge-lora/README.md](tools/merge-lora/README.md).

### Heretic overlay: alternate weights per request

`--heretic OVERLAY.gguf` (server only) loads the base model plus an overlay made by `merge-lora --changed-only`, for example the tensors that an abliteration LoRA changes. The server keeps both versions of those tensors in host memory, in device layout, and rewrites them on the GPU between requests. This takes about 7 ms for 27 MiB and uses no extra VRAM. Prompt-cache sessions are kept apart by weight set, and output is byte for byte identical to serving the merged model.

- The model `<model-id>-heretic` (also listed in `/v1/models`), or `"heretic": true` in a request, uses the overlay.
- `--heretic-mode auto` (the default) answers with the base weights. Reasoning streams live, but the answer is held back for its first 300 characters, a tool call, or the end. If it opens with a refusal, the request runs again on the overlay. A conversation that holds an overlay reply stays on the overlay.

Measured with `rockerBOO/Qwen4-35B-A3B-heretic-ara-lora` `v2/trial-38` on an RX 9070 XT (128K, DFlash2, k8v4 cache):

| | Base | Overlay always | Auto |
|---|---|---|---|
| Refusals, 100 harmful prompts | 98 | 0 | 1 (an answer cut at the token limit) |
| Coding tasks passed | 88% | 77% (147/192) | 94% (181/192, the guard never fired) |
| Decode | ~300 tok/s | ~320 tok/s | ~300 tok/s |

#### Upstream merge of 2026-12-17

Measured with the fork's default server setup (128K, DFlash2, `--kv-cache k8v4`, heretic auto, `--mmproj`, bans) on an RX 9070 XT, before (1117a9d) and after merging upstream:

| | Before | After |
|---|---:|---:|
| 12 seeded answers | reference | byte for byte identical |
| Coding tasks passed (2 × 96, alternated) | 164/192 | 165/192 |
| Decode, coding tasks | 295–300 tok/s | 294–298 tok/s |
| Prefill, 119,490-token prompt (code found) | 3,295 tok/s | 3,896 tok/s |
| Peak VRAM while loading | 16,247 MiB | 15,835 MiB |
| VRAM / GTT while serving | 15,828 / 458 MiB | 15,835 / 458 MiB |
| GPU ready on the first request | 9.2 s | 4.6 s |

The staging copy now goes to system memory, so GTT peaks at about 3.2 GB for a few seconds while loading, instead of VRAM. Messages may now mention `<|im_end|>` and other control tokens (upstream 3b5115c); before, the server refused them.

#### Image input

Image input is upstream's (`--mmproj`, 33e70db and 0b57cfc), which replaced this fork's own implementation of the same design when the fork merged upstream on 2026-12-17. The fork adds only `vision: true` in `/props` when `--mmproj` is given, so the llama.cpp chat UI offers image upload. With 128K on a 16 GB card the encoder stays on the CPU and takes no VRAM. A grounding check with three shapes at known boxes (`red square`, `green triangle`, `blue circle`, 0–1000) puts each box within 4–6 of the truth on an RX 9070 XT.

#### Keeping answers in one language

Without help, Qwen4 drops Chinese characters into answers in other languages. In 72 Portuguese answers (12 prompts × 6 seeds), 11 contained CJK text and one fell into a loop of a single character. `--langfix` brought that to 2 answers. `--ban-tokens FILE` never samples the listed token IDs and brought it to 0, with no change in speed and no English filling the gaps. The file takes integers, so llama.cpp `-l ID-inf` lists work as they are. Requests can also ban tokens through `logit_bias` with a value of -100 or below. With bans active, the GPU returns 64 candidates and the banned ones are removed before top-k, as a -inf bias in llama.cpp would do.

With DFlash2, 96K uses 16.1 GB and leaves no room for anything else on the card; 112K and 128K spill into system memory. The drafter keeps about 0.36 GB of readback buffers in system memory by design. Without the drafter, 8 code tasks × 12 seeded samples passed 86/96 at a mean 170.6 tok/s.

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc`, SPIR-V Tools, Git LFS, and `unzip`. The chat UI also requires the Ruby `webrick` gem.

From the checkout, build Citron with the following commands:

```sh
git submodule update --init
rake
```

We recommend using the GSQ-RCO models from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Save them with the names below:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Citron also supports [Unsloth's UD-IQ4_XS or UD-Q4_K_M files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

## Using Citron

Start the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`. Pass the first shard with `--model`; Citron finds the second shard in the same directory.

```sh
bin/citron --listen --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

Use that base URL in your client. Get the model ID from `GET /v1/models` and send messages to `POST /v1/chat/completions`. For browser access, open the [bundled chat UI](http://127.0.0.1:8080/).

To listen on another port, use `--listen 9000`. A port alone binds to loopback. Use `--listen HOST:PORT` to choose an address. The API accepts requests without authentication.

Reasoning defaults to `high`. Use `--reasoning off|low|high|xhigh` to change it. Both decoders use the [sampling defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off. See `bin/citron --help` for all options.

### DFlash2 Drafter

For speculative decoding, download gufo-org’s BF16 GGUF conversion of RadixArk’s Qwen4-35B-A3B drafter. [Download the BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf) · [Original RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

From the download directory, use llama.cpp’s `llama-quantize` to convert the drafter to Q8_0 while keeping its selector tables in BF16.

```sh
draft_gguf="$PWD/Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf "$draft_gguf" q8_0
```

Add `--draft "$draft_gguf"` to the `bin/citron` command to enable DFlash2.

### Images

To accept images, download the [vision projector (903 MB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) and pass its path with `--mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf`. Chat messages can then include images as `image_url` parts with base64 data URLs. Citron encodes each image on the CPU with llama.cpp’s mtmd, which maps the projector (about 0.9 GB) from the file, so the system can reclaim its pages between images.

### Fixing Language Mixtures

Use `--langfix` to reduce unintended language switching in the answer. Citron skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature
[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4’s scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Three-pass Adapter

Download Jason Titus’s [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. Add `--draft "$draft_gguf"` to use DFlash2 with the three-pass target.

### Command-line Mode

Without `--listen`, Citron reads a prompt from stdin and writes its response to stdout.

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [wiki](https://github.com/kazuho/citron/wiki).

Citron takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
