<div align="center">

# ReCue

### Hidden-State Recycling for Vision-Language Speculative Decoding

[Paper](https://arxiv.org/abs/2611.40301) · [Method](#method) · [Performance](#performance) · [Installation](#installation) · [Models](#models) · [Quickstart](#quickstart) · [SGLang](#sglang) · [Citation](#citation)

</div>

Official implementation of **ReCue**.

<p align="center">
  <a href="assets/teaser.pdf"><img src="assets/teaser.png" width="100%" alt="Illustrative video example of ReCue using visually conditioned hidden states to select a cached continuation."></a>
  <br>
  <sub>Figure 1. An illustrative example of hidden-state recycling for video-conditioned generation.</sub>
</p>

## Method

ReCue recycles visually conditioned target states to score cached predictions for speculative decoding. It estimates the state after the sampled root using a lightweight residual predictor or a compatible transition from the request history. The frozen language head reranks successor candidates in this state, and cached predictions and text continuations expand a 64-node draft tree for target verification.

<p align="center">
  <a href="assets/framework.pdf"><img src="assets/framework.png" width="100%" alt="ReCue framework: visual-conditioned state estimation, frozen language-head reranking, contextual draft-tree expansion, and target verification with cache updates."></a>
  <br>
  <sub>Figure 3. The ReCue decoding framework. Click either figure to open the vector PDF.</sub>
</p>

The release includes the final paper configuration, trained predictors, and prediction banks for three vision-language models, with native inference and SGLang integration.

## Performance

Results from the main paper, measured on NVIDIA A40 with BF16, batch size 1, and greedy decoding. Speedup is pooled decode throughput relative to paired autoregressive decoding (AR). MAT is the mean number of accepted tokens per verification round.

### Image decoding

Pooled over MM-Vet, TextVQA, ScienceQA, CharXiv, and MMMU-Pro.

<table>
  <tr>
    <td valign="top" align="center" width="33%">
      <strong>Qwen2.5-VL-7B</strong>
      <table>
        <thead><tr><th align="left">Method</th><th>MAT</th><th>Speedup</th></tr></thead>
        <tbody>
          <tr><td colspan="3" align="left"><strong>Draft-model baselines</strong></td></tr>
          <tr><td align="left">EAGLE-2</td><td align="right">3.73</td><td align="right">1.96×</td></tr>
          <tr><td align="left">Medusa</td><td align="right">1.89</td><td align="right">1.39×</td></tr>
          <tr><td align="left">ViSpec</td><td align="right">3.44</td><td align="right">2.04×</td></tr>
          <tr><td align="left">HiViS</td><td align="right"><strong>3.75</strong></td><td align="right">2.28×</td></tr>
          <tr><td align="left">EAGLE-3</td><td align="right">2.48</td><td align="right">1.72×</td></tr>
          <tr><td colspan="3" align="left"><strong>Prediction-recycling baselines</strong></td></tr>
          <tr><td align="left">Token Recycling</td><td align="right">2.60</td><td align="right">2.34×</td></tr>
          <tr><td align="left">RACER</td><td align="right">2.65</td><td align="right">2.36×</td></tr>
          <tr><td align="left">RECAP</td><td align="right">3.16</td><td align="right">2.71×</td></tr>
          <tr><td align="left"><strong>ReCue</strong></td><td align="right">3.53</td><td align="right"><strong>3.05×</strong></td></tr>
        </tbody>
      </table>
    </td>
    <td valign="top" align="center" width="33%">
      <strong>Qwen3-VL-8B</strong>
      <table>
        <thead><tr><th align="left">Method</th><th>MAT</th><th>Speedup</th></tr></thead>
        <tbody>
          <tr><td colspan="3" align="left"><strong>Draft-model baselines</strong></td></tr>
          <tr><td align="left">DSpark</td><td align="right">3.03</td><td align="right">2.42×</td></tr>
          <tr><td align="left">JetSpec</td><td align="right">2.75</td><td align="right">2.26×</td></tr>
          <tr><td align="left">DFlash2</td><td align="right">3.07</td><td align="right">2.34×</td></tr>
          <tr><td align="left">DFlash</td><td align="right">2.76</td><td align="right">2.29×</td></tr>
          <tr><td align="left">EAGLE-3</td><td align="right"><strong>3.43</strong></td><td align="right">2.35×</td></tr>
          <tr><td colspan="3" align="left"><strong>Prediction-recycling baselines</strong></td></tr>
          <tr><td align="left">Token Recycling</td><td align="right">2.54</td><td align="right">2.13×</td></tr>
          <tr><td align="left">RACER</td><td align="right">2.61</td><td align="right">2.17×</td></tr>
          <tr><td align="left">RECAP</td><td align="right">3.03</td><td align="right">2.46×</td></tr>
          <tr><td align="left"><strong>ReCue</strong></td><td align="right">3.29</td><td align="right"><strong>2.68×</strong></td></tr>
        </tbody>
      </table>
    </td>
    <td valign="top" align="center" width="33%">
      <strong>LLaVA-NeXT Vicuna-7B</strong>
      <table>
        <thead><tr><th align="left">Method</th><th>MAT</th><th>Speedup</th></tr></thead>
        <tbody>
          <tr><td colspan="3" align="left"><strong>Draft-model baselines</strong></td></tr>
          <tr><td align="left">DREAM-S</td><td align="right">2.53</td><td align="right">1.38×</td></tr>
          <tr><td align="left">DREAM</td><td align="right">2.71</td><td align="right">1.45×</td></tr>
          <tr><td align="left">EAGLE-2</td><td align="right">2.69</td><td align="right">1.59×</td></tr>
          <tr><td align="left">HiViS</td><td align="right"><strong>4.23</strong></td><td align="right">2.65×</td></tr>
          <tr><td align="left">ViSpec</td><td align="right">4.08</td><td align="right">2.51×</td></tr>
          <tr><td colspan="3" align="left"><strong>Prediction-recycling baselines</strong></td></tr>
          <tr><td align="left">Token Recycling</td><td align="right">2.61</td><td align="right">2.00×</td></tr>
          <tr><td align="left">RACER</td><td align="right">2.77</td><td align="right">2.12×</td></tr>
          <tr><td align="left">RECAP</td><td align="right">3.19</td><td align="right">2.39×</td></tr>
          <tr><td align="left"><strong>ReCue</strong></td><td align="right">3.81</td><td align="right"><strong>2.84×</strong></td></tr>
        </tbody>
      </table>
    </td>
  </tr>
</table>

### Video decoding

Pooled over VideoDetailCaption, MVBench, Video-MME, MLVU, and LongVideoBench.

<table>
  <tr>
    <td valign="top" align="center" width="50%">
      <strong>Qwen2.5-VL-7B</strong>
      <table>
        <thead><tr><th align="left">Method</th><th>MAT</th><th>Speedup</th></tr></thead>
        <tbody>
          <tr><td colspan="3" align="left"><strong>Draft-model baselines</strong></td></tr>
          <tr><td align="left">SpecVLM</td><td align="right"><strong>4.81</strong></td><td align="right">1.12×</td></tr>
          <tr><td align="left">ViSpec</td><td align="right">2.91</td><td align="right">1.74×</td></tr>
          <tr><td align="left">HiViS</td><td align="right">3.68</td><td align="right">2.22×</td></tr>
          <tr><td align="left">ParallelVLM</td><td align="right">1.65</td><td align="right">1.26×</td></tr>
          <tr><td colspan="3" align="left"><strong>Prediction-recycling baselines</strong></td></tr>
          <tr><td align="left">RECAP</td><td align="right">2.83</td><td align="right">2.18×</td></tr>
          <tr><td align="left"><strong>ReCue</strong></td><td align="right">3.05</td><td align="right"><strong>2.37×</strong></td></tr>
        </tbody>
      </table>
    </td>
    <td valign="top" align="center" width="50%">
      <strong>Qwen3-VL-8B</strong>
      <table>
        <thead><tr><th align="left">Method</th><th>MAT</th><th>Speedup</th></tr></thead>
        <tbody>
          <tr><td colspan="3" align="left"><strong>Draft-model baselines</strong></td></tr>
          <tr><td align="left">ParallelVLM</td><td align="right">1.99</td><td align="right">1.14×</td></tr>
          <tr><td align="left">EAGLE-3</td><td align="right"><strong>3.32</strong></td><td align="right">2.40×</td></tr>
          <tr><td colspan="3" align="left"><strong>Prediction-recycling baselines</strong></td></tr>
          <tr><td align="left">Token Recycling</td><td align="right">2.48</td><td align="right">2.15×</td></tr>
          <tr><td align="left">RACER</td><td align="right">2.42</td><td align="right">2.09×</td></tr>
          <tr><td align="left">RECAP</td><td align="right">2.89</td><td align="right">2.46×</td></tr>
          <tr><td align="left"><strong>ReCue</strong></td><td align="right">3.02</td><td align="right"><strong>2.57×</strong></td></tr>
        </tbody>
      </table>
    </td>
  </tr>
</table>

### SGLang decoding

Single-request results on Qwen3-VL-8B, with speedup measured against AR in the same SGLang backend.

<table>
  <thead>
    <tr><th rowspan="2" align="left">Method</th><th colspan="2">Image</th><th colspan="2">Video</th></tr>
    <tr><th>MAT</th><th>Speedup</th><th>MAT</th><th>Speedup</th></tr>
  </thead>
  <tbody>
    <tr><td align="left">N-gram</td><td align="right">1.91</td><td align="right">1.57×</td><td align="right">2.23</td><td align="right">1.55×</td></tr>
    <tr><td align="left">RACER</td><td align="right">2.56</td><td align="right">1.93×</td><td align="right">2.65</td><td align="right">1.43×</td></tr>
    <tr><td align="left">EAGLE-3</td><td align="right"><strong>3.33</strong></td><td align="right">1.98×</td><td align="right"><strong>3.50</strong></td><td align="right">1.81×</td></tr>
    <tr><td align="left"><strong>ReCue</strong></td><td align="right">3.20</td><td align="right"><strong>2.47×</strong></td><td align="right">3.27</td><td align="right"><strong>2.14×</strong></td></tr>
  </tbody>
</table>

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
@misc{ma2026recuehiddenstaterecyclingvisionlanguage,
  title         = {ReCue: Hidden-State Recycling for Vision-Language Speculative Decoding},
  author        = {Ziyang Ma and Zihong Zhang and Lefei Zhang and Baoyuan Qi and Zuchao Li},
  year          = {2026},
  eprint        = {2611.40301},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.40301}
}
```

## Acknowledgements

The implementation builds on [RACER](https://github.com/hkr04/RACER), [Transformers](https://github.com/huggingface/transformers), and [SGLang](https://github.com/hkr04/sglang). See [NOTICE](NOTICE) for upstream attributions and licenses.
