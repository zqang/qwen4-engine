# qwen4-engine (q4e)

A from-scratch C++/CUDA inference engine for **one model on one consumer GPU**: Qwen4-35B-A3B (UD-IQ4_XS GGUF) on a
12 GB NVIDIA card, with the MoE experts kept in system RAM. `q4e.exe` is a drop-in replacement for `llama-server`: it
takes llama-server's command-line flags and serves the same OpenAI-compatible API (chat, completions, streaming, tool
calls, thinking). llama.cpp b13171 is used only as the test oracle; no llama.cpp code is compiled into q4e.

Goal: write tokens faster than llama.cpp with the same weights and the same output distribution.

## Results

Test PC: RTX 3080 Ti 12 GB (PCIe 4.0 x16), Core i5-12600KF, 96 GB DDR4-2133, Windows, NVIDIA driver 621.47,
CUDA 13.5. Baseline: llama-server b13171 (CUDA build) on the same PC, with its best flags from a sweep
(`tests/golden/llama-gpu.args`: experts on the CPU side with its MoE cache, MTP with 2 drafts). Model: the SC117
abliterated variant of Qwen4-35B-A3B UD-IQ4_XS.

### Speed

| Measure | llama-server b13171 | q4e | Change |
|---|---|---|---|
| Decode, no MTP (`q4e bench`, 512-token prompt, 128 greedy tokens) | 85 tok/s | 126–146 tok/s | ×1.5–1.7 |
| Decode, long answers with thinking on (server, 40 GSM8K questions) | 87.9 tok/s (MTP) | 132.0 tok/s (MTP, 1 draft) | ×1.50 |
| Decode, best case with MTP (`q4e mtpbench`) | 87–97 tok/s | 158 tok/s | ×1.6–1.8 |
| Prompt read, 9.5K-token prompt | 1,300–2,000 tok/s | 2,440–2,530 tok/s | 134 % of llama-server |
| First token, new 46-token prompt | 258 ms | 134–162 ms | 1.6–1.9× faster |
| First token, 13.8K-token first turn | 7.70 s | 5.20–5.33 s | 31–32 % less |
| First token, prompt already cached | 74.6 ms | 27–29 ms | 2.6× faster |
| Start to ready (`/health` 200, page cache warm) | 9.9–10.8 s | 8.8–9.1 s | |

- First-token times are from a fresh server. After `tools/bench.py` had filled the expert cache with its long prompts,
  one run gave 356 ms for the new short prompt.
- The official unsloth file on the same PC (MTP, 1 draft): `tools/bench.py` decode median 125.7 tok/s (117–149),
  prompt read 2,351–2,416 tok/s at 11.6K tokens; on a fresh server, first token 211 ms for the new short prompt and
  5.72 s for the 13.8K-token turn.
- Over the GSM8K + MMLU suite (mostly short answers) q4e decodes at 117.4 tok/s with MTP off and 120.6 tok/s
  with 1 draft.
- MTP gives ×1.03 on short answers and ×1.08 on long reasoning in the server. A 2-token verify step costs about 1.75
  plain steps, because each token brings mostly its own experts and their cache misses.
- Memory at `-c 32768`: 11,642 of 12,288 MiB VRAM. Process commit 28,100–28,600 MiB idle and up to 30,900 MiB after a
  30K-token prompt; Windows (WDDM) counts all VRAM allocations in the process commit.

### Accuracy

Greedy, thinking off unless stated. The differences are within noise (exact McNemar / sign tests, p = 0.56–0.84).

| Test | llama-server b13171 | q4e |
|---|---|---|
| GSM8K, 100 questions | 98 | 99 |
| MMLU, 200 questions | 175 | 176 |
| GSM8K with thinking on, 40 questions | 39 | 40 |
| Tool-call turns, 200 sampled at temperature 1.0 | 200 valid | 200 valid |

MTP is lossless: with 1 draft every answer above is byte-equal to the answer with MTP off.

Distance of the next-token distribution from llama.cpp's CUDA build (KL divergence; lower is closer). llama.cpp's own
CUDA and CPU builds differ by more than q4e and llama.cpp CUDA do:

| Text | Positions | KLD q4e vs llama CUDA | Same top-1 | KLD llama CUDA vs llama CPU | Same top-1 |
|---|---|---|---|---|---|
| wikitext-2 | 2,044 | 0.0185 | 93.69 % | 0.0312 | 92.03 % |
| long (2 × 8,192 tokens) | 8,190 | 0.0155 | 94.77 % | 0.0286 | 93.39 % |
| chat: story | 520 | 0.0419 | 93.27 % | 0.0924 | 89.81 % |
| chat: code | 525 | 0.0023 | 99.81 % | 0.0063 | 99.43 % |
| chat: math | 538 | 0.0134 | 95.72 % | 0.0281 | 93.68 % |
| chat: tools | 530 | 0.0112 | 98.11 % | 0.0332 | 96.60 % |
| tool-call chat, 3 turns | 1,832 | 0.0135 | 97.11 % | 0.0353 | 95.03 % |

## What makes it faster

llama.cpp spends about 11.7 ms per token on this PC: about 3.5 ms waiting for experts over PCIe, and about 8.2 ms on the
GPU running about 2,484 small kernels per token. q4e attacks both parts:

1. **One CUDA graph per decode step, fused kernels.** 536 kernel launches per token. RMS norm, quantisation and the
   matvec run in one kernel; the router does softmax, top-8 and the cache lookup in its last block; the 8 routed
   experts and the shared expert run in one gate/up and one down kernel.
2. **A VRAM LRU cache for experts**, filled from a pinned copy of all experts in RAM. A missed expert's blocks copy their
   own rows over PCIe right before they compute, and the router orders the misses first. Hit rate 95–98 %.
3. **A cheap output head:** a repacked Q6_K matvec and a GPU top-64. The host reads all logits only when the sampler
   needs more than the 64 candidates.
4. **Batched prefill:** chunks of up to 2,048 tokens run as GEMMs, with a ring of expert uploads behind the compute.
   Chunks of up to 512 tokens upload only the experts they route to (a 128-token follow-up: 266 ms instead of 484 ms).
5. **Prompt cache in RAM** (`--cache-ram`) with exact resume, so a second turn reuses the cached prefix. Appends of up to
   20 tokens run as batched 4-token decode steps.
6. **MTP self-speculative decoding** with the model's own MTP layer and 1 fixed draft. The verify step is a batched
   2-column decode step, and prefill fills the MTP layer's KV with GEMMs (prompt read with MTP on: +21 %).

Measured and rejected (gain below 5 %, or slower): expert prefetch, LFU and other cache policies, a reduced-vocabulary
draft head, an adaptive draft length, and a different KV / cache split.

The design limit on this card is about 285 tok/s (all GPU reads at 80 % of 912 GB/s, uploads hidden behind compute).

## Requirements

- **Windows x64.** The model reader uses Win32 file mapping and the build uses MSVC; Linux needs a small port.
- **NVIDIA GPU with compute capability 8.6 or newer** (RTX 30, 40 or 50 series) and **12 GB VRAM or more**. A source
  build holds sm_86 code and PTX; on an RTX 50 series card the driver compiles the PTX at the first start (slow once;
  the driver caches the result). The release binary also holds sm_120 code for RTX 50 series cards. The expert cache is sized from free VRAM, so a card with more VRAM gets a larger cache.
- **RAM:** q4e pins about 16 GiB of RAM for the experts. Use 32 GB at minimum; it was tested with 96 GB.
- **Driver:** an NVIDIA driver with CUDA 13 support. Built and tested with 621.47.
- **To build from source:** Visual Studio 2022 with the C++ desktop workload, and CUDA Toolkit 13.5.
- **Model:** Qwen4-35B-A3B UD-IQ4_XS, both GGUF shards in one folder. q4e refuses any other file. These pass
  `q4e check-model`:
  - [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), folder `UD-IQ4_XS` (the official
    quantisation; same tensor layout; its numbers are under Results).
  - [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF), folder
    `UD-IQ4_XS` (the file all results above come from).

## Build

### Prebuilt binary

[Releases](https://github.com/zqang/qwen4-engine/releases) has `q4e.exe` for Windows x64. It needs only the NVIDIA
driver (no Visual Studio, no CUDA Toolkit). It holds sm_86 code, sm_86 PTX and sm_120 code, built with:

```bat
build.bat build\q4e.exe "NVEXTRA=-gencode arch=compute_120,code=sm_120"
```

Check the download against `SHA256SUMS.txt`, for example `certutil -hashfile q4e-v0.1.0-win-x64.zip SHA256`.

### From source

`build.bat` loads Visual Studio 2022 Community and CUDA 13.5 from their default folders; edit its two paths if yours
differ. Then, in the project folder:

```bat
build.bat build\q4e.exe
```

The result is one file, `build\q4e.exe` (static CRT and static CUDA runtime). `build.bat` with no target also builds the
test tools.

## Run

```bat
build\q4e.exe check-model -m D:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
build\q4e.exe -m D:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --host 127.0.0.1 --port 8080 -c 32768 -np 1 -fa on -ngl 99 -t 6 -ot per_layer_token_embd=CPU --jinja -ncmoe 40 --moe-cache-cpu-share 0.5 -b 2048 -ub 2048 --moe-cache-mib auto --cache-ram 2048 --spec-type draft-mtp --spec-draft-n-max 1
```

- Leave out `--spec-type draft-mtp --spec-draft-n-max 1` to run without MTP (528 MiB more VRAM for the expert cache).
- Add `--dry-run` to print the VRAM and commit plan and exit.
- In the NVIDIA Control Panel, set **CUDA - Sysmem Fallback Policy** to **Prefer No Sysmem Fallback** for `q4e.exe`, so
  the driver does not silently move VRAM into slow shared memory.
- One request runs at a time (`-np 1`).

## Benchmark on your own GPU

All benchmark scripts use only the Python 3 standard library and talk to any OpenAI-compatible server. Start q4e as in
[Run](#run), then from the project folder:

```bat
python -I -X utf8 tools\bench.py http://127.0.0.1:8080 q4e-bench.json
python -I -X utf8 tools\ttft.py http://127.0.0.1:8080
python -I -X utf8 tools\eval_tasks.py http://127.0.0.1:8080 tests\data q4e-tasks.json
python -I -X utf8 tools\think_eval.py http://127.0.0.1:8080 tests\data\gsm8k-100.json q4e-think.json
python -I -X utf8 tools\toolcall_gate.py http://127.0.0.1:8080 q4e-tools.json
```

| Script | Measures |
|---|---|
| `tools/bench.py` | Decode tok/s over 12 prompts × 512 tokens, prompt read tok/s at ~2.3K and ~9.4K tokens, 6 sanity checks |
| `tools/ttft.py` | First-token time: warm, cold, and a second turn after a ~10K-token chat |
| `tools/eval_tasks.py` | GSM8K (100) and MMLU (200), thinking off |
| `tools/think_eval.py` | GSM8K (40) with thinking on, and the decode rate over the reasoning text |
| `tools/toolcall_gate.py` | 200 sampled tool-call turns, valid-call rate |

For a fair comparison, run the same five commands against llama-server b13171 on the same PC with the flags in
`tests/golden/llama-gpu.args`, then compare item by item:

```bat
python -I tools\paired.py llama-tasks.json q4e-tasks.json
```

## Repository

| Path | What |
|---|---|
| `src/` | The engine: GGUF reader, tokenizer, CUDA kernels and decode/prefill (`engine.cu`), chat template, tool-call grammar and parser, HTTP server |
| `tools/` | Benchmarks and test drivers. `refdump.cpp` is the llama.cpp reference dumper. Several shell scripts drove the author's own test machines (hosts and paths are theirs); they show how each number was made |
| `tests/` | Golden files, CPU-only checks, and the GSM8K / MMLU question sets in `tests/data/` |
| `ref/` | Python reference ops and the llama.cpp b13171 sources read as the specification (never compiled into q4e) |
| `vendor/` | cpp-httplib, nlohmann/json, and llama.cpp headers for `refdump` |

Code comments cite `PLAN.md` and `DESIGN.md`. Those design notes are not part of this repository.

## Limits

- One model file layout only (Qwen4-35B-A3B UD-IQ4_XS). Other models or quantisations need engine changes.
- Windows only, one request at a time.
- Tested on one RTX 3080 Ti. Results on other GPUs are welcome.

## License

MIT, see [LICENSE](LICENSE). Third-party parts keep their own licenses:

- `vendor/httplib.*`: cpp-httplib, MIT (`vendor/LICENSE-httplib`). `vendor/json.hpp`: nlohmann/json, MIT (in the file).
- `vendor/llama-headers/` and `ref/spec/`: llama.cpp b13171, MIT (`ref/spec/LICENSE`). Parts of `src/` (tokenizer, chat
  template, tool-call grammar and parser, sampler) follow llama.cpp's behaviour and code, under the same license.
- `ref/vendor/ggufq/`: from llama.cpp's gguf-py, MIT (`ref/vendor/ggufq/LICENSE`).
- `tests/data/`: subsets of GSM8K (OpenAI, MIT) and MMLU (Hendrycks et al., MIT).
- `q4e.exe` links the NVIDIA CUDA Runtime (`cudart_static.lib`) and the MSVC runtime statically; the CUDA Runtime is
  under the NVIDIA CUDA Toolkit EULA, not under MIT.
- Model weights are not included; see the model cards for their license.
