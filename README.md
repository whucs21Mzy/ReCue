<div align="center">

# ReCue

### Hidden-State Recycling for Vision-Language Speculative Decoding

[Performance](#performance) · [Installation](#installation) · [Models](#models) · [Quickstart](#quickstart) · [SGLang](#sglang) · [Citation](#citation)

</div>

Official implementation of **ReCue**.

ReCue recycles visually conditioned target states to score cached predictions for speculative decoding. It estimates the state after the sampled root using a lightweight residual predictor or a compatible transition from the request history. The frozen language head reranks successor candidates in this state, and cached predictions and text continuations expand a 64-node draft tree for target verification.

The release includes the final paper configuration, trained predictors, and prediction banks for three vision-language models, with native inference and SGLang integration.

## Performance

Results from the main paper, measured on NVIDIA A40 with BF16, batch size 1, and greedy decoding. Speedup is pooled decode throughput relative to paired autoregressive decoding (AR). MAT is the mean number of accepted tokens per verification round.

### Native inference

| Target | Input | Fastest baseline (speedup) | ReCue MAT | ReCue speedup |
| --- | --- | --- | ---: | ---: |
| Qwen2.5-VL-7B | Image | RECAP (2.71×) | 3.53 | **3.05×** |
| Qwen3-VL-8B | Image | RECAP (2.46×) | 3.29 | **2.68×** |
| LLaVA-NeXT Vicuna-7B | Image | HiViS (2.65×) | 3.81 | **2.84×** |
| Qwen2.5-VL-7B | Video | HiViS (2.22×) | 3.05 | **2.37×** |
| Qwen3-VL-8B | Video | RECAP (2.46×) | 3.02 | **2.57×** |

Image results pool MM-Vet, TextVQA, ScienceQA, CharXiv, and MMMU-Pro. Video results pool VideoDetailCaption, MVBench, Video-MME, MLVU, and LongVideoBench.

<details open>
<summary>Image decoding: full baseline comparisons</summary>

#### Qwen2.5-VL-7B

| Method | MAT | Speedup |
| --- | ---: | ---: |
| EAGLE-2 | 3.73 | 1.96× |
| Medusa | 1.89 | 1.39× |
| ViSpec | 3.44 | 2.04× |
| HiViS | **3.75** | 2.28× |
| EAGLE-3 | 2.48 | 1.72× |
| Token Recycling | 2.60 | 2.34× |
| RACER | 2.65 | 2.36× |
| RECAP | 3.16 | 2.71× |
| **ReCue** | 3.53 | **3.05×** |

#### Qwen3-VL-8B

| Method | MAT | Speedup |
| --- | ---: | ---: |
| DSpark | 3.03 | 2.42× |
| JetSpec | 2.75 | 2.26× |
| DFlash2 | 3.07 | 2.34× |
| DFlash | 2.76 | 2.29× |
| EAGLE-3 | **3.43** | 2.35× |
| Token Recycling | 2.54 | 2.13× |
| RACER | 2.61 | 2.17× |
| RECAP | 3.03 | 2.46× |
| **ReCue** | 3.29 | **2.68×** |

#### LLaVA-NeXT Vicuna-7B

| Method | MAT | Speedup |
| --- | ---: | ---: |
| DREAM-S | 2.53 | 1.38× |
| DREAM | 2.71 | 1.45× |
| EAGLE-2 | 2.69 | 1.59× |
| HiViS | **4.23** | 2.65× |
| ViSpec | 4.08 | 2.51× |
| Token Recycling | 2.61 | 2.00× |
| RACER | 2.77 | 2.12× |
| RECAP | 3.19 | 2.39× |
| **ReCue** | 3.81 | **2.84×** |

</details>

<details>
<summary>Video decoding: full baseline comparisons</summary>

#### Qwen2.5-VL-7B

| Method | MAT | Speedup |
| --- | ---: | ---: |
| SpecVLM | **4.81** | 1.12× |
| ViSpec | 2.91 | 1.74× |
| HiViS | 3.68 | 2.22× |
| ParallelVLM | 1.65 | 1.26× |
| RECAP | 2.83 | 2.18× |
| **ReCue** | 3.05 | **2.37×** |

#### Qwen3-VL-8B

| Method | MAT | Speedup |
| --- | ---: | ---: |
| ParallelVLM | 1.99 | 1.14× |
| EAGLE-3 | **3.32** | 2.40× |
| Token Recycling | 2.48 | 2.15× |
| RACER | 2.42 | 2.09× |
| RECAP | 2.89 | 2.46× |
| **ReCue** | 3.02 | **2.57×** |

</details>

### SGLang

Single-request results on Qwen3-VL-8B, with speedup measured against AR in the same SGLang backend.

| Method | Image MAT | Image speedup | Video MAT | Video speedup |
| --- | ---: | ---: | ---: | ---: |
| N-gram | 1.91 | 1.57× | 2.23 | 1.55× |
| RACER | 2.56 | 1.93× | 2.65 | 1.43× |
| EAGLE-3 | **3.33** | 1.98× | **3.50** | 1.81× |
| **ReCue** | 3.20 | **2.47×** | 3.27 | **2.14×** |

## Installation

Use Linux, Python 3.10 or later, an NVIDIA GPU with BF16 support, and a C++17 compiler.

```bash
git clone https://github.com/whucs21Mzy/ReCue.git
cd ReCue
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The native backend uses PyTorch 2.5.1, Transformers 4.57.0, and Triton 3.1.0. Installation builds the Cython/C++ tree extension and installs the Python dependencies.

## Models

| Target checkpoint | ReCue resources |
| --- | --- |
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | [qwen2.5-vl-7b](recue/resources/qwen2.5-vl-7b) |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | [qwen3-vl-8b](recue/resources/qwen3-vl-8b) |
| [LLaVA-NeXT Vicuna-7B](https://huggingface.co/llava-hf/llava-v1.6-vicuna-7b-hf) | [llava-next-vicuna-7b](recue/resources/llava-next-vicuna-7b) |

Each resource bundle contains a predictor with approximately 1.2M parameters, a frozen prediction bank, and successor priors. The tree weights and resource checksums are stored in [profiles.json](recue/profiles.json).

Download a target checkpoint from the links above and pass its local directory to `--model`. ReCue selects the matching resource bundle automatically.

## Quickstart

### Image generation

```bash
CUDA_VISIBLE_DEVICES=0 recue \
  --model /path/to/Qwen3-VL-8B-Instruct \
  --image /path/to/image.jpg \
  --prompt "Describe the image in detail." \
  --output outputs/image
```

Generation uses greedy decoding, natural EOS stopping, and a default cap of 1,024 new tokens. The default KV capacity is 4,096 positions; use `--kv-capacity` to reserve more space for longer prompts and outputs, within the target model's context limit.

### Video generation

```bash
CUDA_VISIBLE_DEVICES=0 recue \
  --model /path/to/Qwen3-VL-8B-Instruct \
  --video /path/to/video.mp4 \
  --prompt "Describe the events in the video in chronological order." \
  --kv-capacity 16384 \
  --output outputs/video
```

Qwen targets process up to 32 uniformly sampled frames. LLaVA-NeXT receives a four-frame storyboard in temporal order.

### Request manifests

For multiple requests, create a JSON manifest. Media paths are relative to the manifest:

```json
[
  {"id": "example", "image": "images/example.jpg", "prompt": "Describe the image in detail."}
]
```

```bash
CUDA_VISIBLE_DEVICES=0 recue \
  --model /path/to/Qwen3-VL-8B-Instruct \
  --manifest requests.json \
  --output outputs/batch
```

Each run writes to a new output directory:

- `requests.jsonl`: generated text, token IDs, acceptance lengths, and prefill/decode timings for each request.
- `summary.json`: pooled decode throughput in tokens/s and mean accepted tokens per verification round (MAT).

## SGLang

The SGLang integration uses the same predictor, ranking, and tree implementation as native inference. It supports 64 verification nodes for single-request evaluation and eight nodes for concurrent serving.

<details>
<summary>Setup and server commands</summary>

Use a separate SGLang environment with PyTorch 2.13.0 and Transformers 5.12.1. Install the pinned checkout into that configured environment:

```bash
git clone https://github.com/hkr04/sglang.git ../sglang
git -C ../sglang checkout 1908e47d66eeacfcd1f64e767a98ee907aaf0f39
python scripts/patch_sglang.py ../sglang
python -m pip install --no-deps -e ../sglang/python
python -m pip install --no-deps -e .
```

Launch a single-request server:

```bash
CUDA_VISIBLE_DEVICES=0 python -m recue.serving \
  --model-path /path/to/Qwen3-VL-8B-Instruct \
  --speculative-algorithm RECUE \
  --speculative-num-draft-tokens 64 \
  --disable-radix-cache \
  --chunked-prefill-size -1 \
  --disable-overlap-schedule \
  --disable-cuda-graph
```

For concurrent serving, set `--speculative-num-draft-tokens 8` and replace `--disable-cuda-graph` with:

```bash
--cuda-graph-config '{"decode":{"backend":"full"},"prefill":{"backend":"disabled"}}'
```

ReCue uses one GPU with TP=1 and PP=1. Prefill CUDA graphs remain disabled.

</details>

## Code and tests

```text
recue/
  generate.py       Native decoding and tree verification
  draft.py          State history and root proposals
  kernels.py        GPU matching, scoring, and history updates
  ranking.py        Candidate rank fusion
  csrc/tree.cpp     Contextual tree expansion and suffix retrieval
  models/           Target backends and KV storage
  serving/          SGLang integration
  resources/        Predictors, prediction banks, and priors
```

```bash
python -m unittest discover -s tests
TRITON_INTERPRET=1 python -m unittest discover -s tests -p test_kernels.py
```

## Citation

```bibtex
@misc{ma2026recue,
  title  = {ReCue: Hidden-State Recycling for Vision-Language Speculative Decoding},
  author = {Ziyang Ma and Zihong Zhang and Lefei Zhang and Baoyuan Qi and Zuchao Li},
  year   = {2026},
  url    = {https://github.com/whucs21Mzy/ReCue}
}
```

## Acknowledgements

The implementation builds on [RACER](https://github.com/hkr04/RACER), [Transformers](https://github.com/huggingface/transformers), and [SGLang](https://github.com/hkr04/sglang). See [NOTICE](NOTICE) for upstream attributions and licenses.
