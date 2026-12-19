# Speculative Decoding: replicating "Fast Inference from Transformers via Speculative Decoding"

This project is our attempt to reproduce, end to end, the paper by Leviathan, Kalman and Matias (Google Research):

> *Fast Inference from Transformers via Speculative Decoding* — [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)

This README covers what the paper claims, what we rebuild, how to run it, and how we'll know we got it right.

## The idea in plain words

Large language models generate text one token at a time, and every token needs a full forward pass through a huge model. That is slow, and it is slow for a frustrating reason: the hardware is mostly sitting idle waiting on memory, not doing useful math.

Speculative decoding exploits that idle time. The recipe is:

1. Let a much smaller, cheaper "draft" model guess the next few tokens (say 3 to 5) on its own.
2. Hand all of those guesses to the big "target" model and have it score them **in a single parallel forward pass**.
3. Keep the guesses the big model agrees with, fix the first one it disagrees with, and move on.

The part that makes this more than a heuristic is the acceptance rule. It is a modified rejection-sampling scheme, so the final output is *exactly* distributed as if the big model had generated it alone. No quality trade-off, no retraining, no change to the architecture. You just get the same text faster.

## What we want to replicate

The goal is the whole paper, not just the headline number. Concretely:

- **The algorithm itself**: the draft-then-verify loop, with the rejection-sampling acceptance step and the resampling from the adjusted distribution when a token is rejected. This should work for greedy decoding (temperature 0) and for sampling (temperature 1), as well as top-k / nucleus style settings.
- **The theory**: the acceptance rate α, the expected number of tokens produced per target-model call, `(1 - α^(γ+1)) / (1 - α)`, and the expected wall-time improvement as a function of α, the draft/target cost ratio c, and the number of guesses γ. I want to check that the measured numbers actually follow these formulas and not just that "it got faster".
- **The correctness claim**: an empirical sanity check that outputs from speculative decoding and plain autoregressive sampling really come from the same distribution (and are token-for-token identical under greedy decoding).
- **The experiments**: the paper's main results table, roughly:
  - T5-XXL (11B) as the target, with T5-small, T5-base and T5-large as drafts.
  - English-to-German translation (WMT) and CNN/DailyMail summarization, both at temperature 0 and temperature 1, at batch size 1.
  - Measuring α for each draft/target pairing, and the resulting speedup, which the paper reports as somewhere in the 2x to 3.5x range.
  - The sweep over γ to see where adding more guesses stops paying off.
- **The extras**: the paper also looks at dialogue-style and language modeling setups with other model sizes, and discusses very cheap draft models such as n-gram models. I'll try to cover those where it's feasible with open models.

## What will probably be different

We don't have TPUs or access to the proprietary models used in the paper (like LaMDA), so some things will have to be swapped:

- Open models stand in for the closed ones. The T5 family is available publicly, so the main experiments should be reproducible nearly as written. For anything else I'll pick the closest open equivalents and say so clearly.
- Absolute timings will be different because the hardware is different. What should carry over is the *shape* of the results: α values, relative speedups, and how they move with γ and model size.
- we'll note where the paper under-specifies a detail (exact checkpoints, decoding hyperparameters, how timing was measured) and what we assumed.

## Models

The paper used T5 v1.1 checkpoints fine-tuned per task (target T5-XXL; drafts T5-small, T5-base, T5-large). We use the original `google-t5` checkpoints instead: they were pretrained on a multi-task mixture that includes WMT EnDe and CNN/DM, so they work out of the box with the `translate English to German:` and `summarize:` prefixes, and the whole family shares one tokenizer.

| Model | Params | Download (fp32) | In bf16/fp16 | Link |
|---|---|---|---|---|
| t5-small | 60M | 0.24 GB | ~0.12 GB | https://huggingface.co/google-t5/t5-small |
| t5-base | 220M | 0.89 GB | ~0.45 GB | https://huggingface.co/google-t5/t5-base |
| t5-large | 770M | 2.95 GB | ~1.5 GB | https://huggingface.co/google-t5/t5-large |
| t5-3b | 3B | 11.41 GB | ~5.7 GB | https://huggingface.co/google-t5/t5-3b |
| t5-11b (the "XXL") | 11B | 45.23 GB | ~22.6 GB | https://huggingface.co/google-t5/t5-11b |

Notes:

- Sizes are for a single weight file. The Hugging Face repo pages show a larger total (about 34 GB for t5-3b, about 90 GB for t5-11b) because each repo stores the same weights in several formats (safetensors, PyTorch `.bin`, TensorFlow `.h5`). `from_pretrained` downloads only one of them.
- t5-3b is the cheaper stand-in target for development; t5-11b is the faithful target.
- On V100s use fp16 (no native bf16), and watch for fp16 overflow/NaNs in the larger T5 models. A100s can use bf16.


## Running on the cluster

The evaluations run as Kubernetes Jobs. Everyone has their own Kubernetes namespace and Docker Hub account, so all per-user settings live in `config.json`; the manifests in `k8s/*.yaml.tmpl` are templates filled in from it.

1. Copy `config.json.example` to `config.json` (it is git-ignored, so it stays yours) and set `namespace` and `dockerhub_namespace` to yours, and `gpu` to the node label you want (`v100`, `a100`, `b200`, ...).
2. Build and push the image:

```bash
image=<dockerhub_namespace>/overfitclub-speculative-decoding:latest
docker build --platform linux/amd64 -t "$image" .
docker push "$image"
```

3. Create the cache volume once with `scripts/apply.sh`, then start a job with `scripts/apply.sh <template>`, e.g. `scripts/apply.sh translation` (add `--dry-run` to check first). It generates `k8s/<template>.yaml` from `k8s/<template>.yaml.tmpl` and `config.json`, then runs `kubectl apply` on it. Use `python3 scripts/generate_manifests.py` to only generate the YAML. Some templates, such as `ngram-t5`, need extra values passed with `--set`; the comment at the top of the template shows how, and you then `kubectl apply -f` the generated file.

On first start a job installs its Python packages (torch etc.) into the PVC under `/cache/venv` and downloads the weights into `/cache/hf`; later jobs reuse both.

**GPU type and `torch_cuda`:** `torch_cuda` in `config.json` selects the torch build that gets installed, and it has to match the GPU you pick in `gpu`:

| GPU (`gpu`) | `torch_cuda` |
|---|---|
| `b200`, `h100`, `h200`, `a100`, `l4`, `l40` | `cu128` (default; tested on B200) |
| `v100` | `cu126` (**not tested yet**) |

- **V100 (Volta):** the cu128 wheels have no kernels for V100, so a job would start but fail at its first GPU operation with `CUDA error: no kernel image is available`. Set `"torch_cuda": "cu126"` and `"gpu": "v100"`, and start the job again. Also keep `dtype` at `float32`, since T5 can overflow in fp16.
- **B200 (Blackwell):** needs cu128. The default PyPI torch wheel is the CUDA 12.6 build and has no Blackwell kernels, which is why we install from PyTorch's own index.
- Changing `torch_cuda` makes the next job reinstall the packages (a few minutes).

## Datasets

The paper's T5 experiments use two tasks: English to German translation (WMT EnDe) and CNN/DailyMail summarization. It's GPT-like experiment uses lm1b. T5's own code loads the first two from TensorFlow Datasets (TFDS). WMT can be loaded at T5's pinned version. CNN/DM cannot: T5 pins version 3.1.0, but current TFDS (checked on 4.9.10) refuses to load it and offers only 3.4.0, so use 3.4.0. Sizes below are the ones TFDS lists, in its own units (GiB/MiB).

| Dataset | TFDS id (pinned) | Splits (examples) | Download | Prepared on disk | Link |
|---|---|---|---|---|---|
| WMT En-De (T2T config) | `wmt_t2t_translate/de-en:1.0.0` | train 4,592,289 / validation 3,000 / test 3,003 | 1.61 GiB | 1.39 GiB | https://www.tensorflow.org/datasets/catalog/wmt_t2t_translate |
| CNN/DailyMail (non-anonymized) | `cnn_dailymail:3.4.0` | train 287,113 / validation 13,368 / test 11,490 | 558.32 MiB | 1.29 GiB | https://www.tensorflow.org/datasets/catalog/cnn_dailymail |

```python
import tensorflow_datasets as tfds

wmt = tfds.load("wmt_t2t_translate/de-en:1.0.0", split="test")
cnn = tfds.load("cnn_dailymail:3.4.0", split="test")
```

Notes:

- **Pins:** T5's `tasks.py` uses `wmt_t2t_translate/de-en:1.0.0` (task `wmt_t2t_ende_v003`) and `cnn_dailymail:3.1.0`. Current TFDS loads the WMT pin as-is, but for CNN/DM it rejects 3.1.0 with "cannot be loaded at version 3.1.0, only: 3.4.0". Use 3.4.0. TFDS's release notes say the changes after 3.1.0 only remove an extra space before the added sentence period (which should not affect ROUGE) and add `publisher` and `id` features, so the difference from the paper's setup should be negligible.
- **What the T5 paper says (Section 2.3):** all data comes from TFDS. WMT En-De uses the same training data as Vaswani et al. 2017 (News Commentary v13, Common Crawl, Europarl v7) with newstest2013 as validation. CNN/DM is the non-anonymized version from See et al. 2017.
- **WMT split names:** the TFDS page gives only the counts. The T2T config's script lists newstest2013 as validation and newstest2014 as test, and the 3,000 and 3,003 counts are consistent with that.


## How it works, in maths

One decoding step, with a draft model `Mq` and a target model `Mp`:

1. `Mq` guesses γ tokens one by one. Each draft step costs `Tq`.
2. `Mp` scores all γ+1 positions in one parallel pass (causal attention). That pass costs `Tv`, which is close to the cost `Tp` of a single target step because decoding is memory-bound.
3. Each guess `x ~ q(x)` is kept if `q(x) <= p(x)`. Otherwise it is kept with probability `p(x)/q(x)`. On the first rejection we resample from the residual `norm(max(0, p(x) - q(x)))` and stop. If all γ guesses survive, the target contributes one bonus token.

**Why the output distribution is unchanged.** For any token `x'`:

`P(x = x') = q(x')·min(1, p(x')/q(x')) + (1 - β)·p'(x') = min(q(x'), p(x')) + (p(x') - min(q(x'), p(x'))) = p(x')`

where `β = Σ min(p, q)` is the acceptance probability and `p'` the residual distribution. The resample must use the residual and not `p` itself, since `p` would over-represent tokens where `q` is already low. Classical rejection sampling would need a global bound `M = max p/q` and loop until acceptance. Speculative sampling needs neither, so its acceptance rate stays high.

**Acceptance rate.** `β = 1 - D_LK(p, q)`, where `D_LK(p, q) = ½ Σ |p(x) - q(x)|` is the total variation distance (Lemma 3.3, Theorem 3.5, Corollary 3.6 in the paper). The closer the draft is to the target, the higher β. The average acceptance rate is `α = E[β]`.

Worked example: `q = (cat 0.6, dog 0.3, bird 0.1)` and `p = (cat 0.2, dog 0.7, bird 0.1)` give `β = 0.2 + 0.3 + 0.1 = 0.6` and `D_LK = 0.4`.

**Tokens per iteration and speedup.** With γ guesses the expected number of tokens per target call is `E(α, γ) = (1 - α^(γ+1)) / (1 - α)`. We time the whole run, including the encoder, so our speedup formula is slightly richer than the paper's:

```
S = (b + e) / (e + (γ·c + v + ω) / E_obs)
```

| Symbol | Meaning |
|---|---|
| `E_obs = N / I` | observed tokens per iteration (`N` tokens, `I` iterations) |
| `c = Tq / Tp` | cost of one draft step relative to one target step |
| `v = Tv / Tp` | cost of the verification pass relative to one target step |
| `ω = To / Tp` | rejection and synchronisation overhead |
| `b = Tb / Tp` | baseline step relative to a target step (about 1) |
| `e = n·Te / (N·Tp)` | encoder cost per generated token |

What follows from it: higher α means more tokens per iteration; higher γ costs `γ·Tq` more per iteration; and a bigger encoder share `e` pulls the speedup towards 1. The cost coefficient depends on the hardware as `c = (Bq/W + Lq) / (Bp/W + Lp)`, with `B` the weight bytes, `W` the memory bandwidth and `L` a fixed per-step latency. For a tiny draft `Tq ≈ Lq`. A faster chip (larger `W`) shrinks `Bp/W` but not `Lq`, so `c` rises and the speedup falls. This is our explanation for the H200 results below.

Sanity check on one run (t5-small draft, T = 0, γ = 7, A100): `e = 0.0342`, `b = 1.0072`, `c = 0.04925`, `v = 0.9677`, `ω = 0.0372`, `E_obs = 4.375` give `S = 3.038`, matching the measured 3.04×. `identical_outputs` was 302 of 302 examples, as greedy decoding requires.

## What we replicated

We reproduce the paper's T5-XXL experiments (Table 2), the acceptance-rate table for smaller and cheaper drafts (Table 3), and add a batch-size sweep that the paper does not have.

### Hardware

At batch 1 decoding speed is set by memory bandwidth, not FLOPs, on every chip.

| | Paper: TPU-v4 | Ours: A100 80GB | Ours: H200 |
|---|---|---|---|
| Memory | 32 GiB HBM2 | 80 GB HBM2e | 141 GB HBM3e |
| Memory bandwidth | 1.2 TB/s | about 2.0 TB/s | 4.8 TB/s |
| Peak bf16 compute | 275 TFLOPS | 312 TFLOPS | about 990 TFLOPS |
| Sharding | none, batch 1 on one chip | none, t5-11b fits on one GPU | none |
| Software | JAX, T5X | PyTorch, HF Transformers, `torch.compile` (CUDA graphs), static KV cache | same as A100 |

### Setup compared with the paper

| | Paper (Leviathan et al.) | Ours |
|---|---|---|
| Target `Mp` | T5-XXL v1.1, 11B | `t5-11b` (original T5), 11B |
| Drafts `Mq` | T5-small 77M, base 250M, large 800M | `t5-small` 60M, `t5-base` 220M, `t5-large` 770M |
| Size ratio (target / draft) | about 143×, 44×, 14× | about 183×, 50×, 14× |
| Fine-tuning | fine-tuned on WMT EnDe and on CNN/DM | none, T5's multi-task pre-training already covers both tasks |
| Tasks | EnDe translation, CNN/DM summarization | same (WMT newstest2014, CNN/DM test) |
| Decoding | T = 0 and 1, γ = 3, 5, 7, batch 1 | same γ per setting, batch 1 (plus a 1 to 32 sweep) |
| α measured on | 10K tokens generated by `Mp` | at least 10K generated tokens, at most 512 new tokens per input |
| Speed baseline | T5X autoregressive decoding | our own autoregressive decoding, same GPU and settings |

Speed optimisations in our runner: CUDA graphs via `torch.compile`, warm start, vectorised sampling and verification, and fewer GPU-CPU synchronisation calls.

### Table 2: T5-XXL, acceptance rate and speedup

Δ is ours minus the paper. Speedups are walltime against autoregressive decoding on the same device.

| Task | Draft | T | γ | α paper | α ours | Δα | Speed paper | Speed A100 | Speed H200 |
|---|---|---|---|---|---|---|---|---|---|
| EnDe | t5-small | 0 | 7 | 0.75 | 0.84 | +0.09 | 3.4× | 3.0× (-0.4) | 2.5× (-0.9) |
| EnDe | t5-base | 0 | 7 | 0.80 | 0.87 | +0.07 | 2.8× | 2.6× (-0.2) | 1.9× (-0.9) |
| EnDe | t5-large | 0 | 7 | 0.82 | 0.89 | +0.07 | 1.7× | 1.9× (+0.2) | 1.3× (-0.4) |
| EnDe | t5-small | 1 | 7 | 0.62 | 0.71 | +0.09 | 2.6× | 2.2× (-0.4) | 1.8× (-0.8) |
| EnDe | t5-base | 1 | 5 | 0.68 | 0.77 | +0.09 | 2.4× | 2.2× (-0.2) | 1.7× (-0.7) |
| EnDe | t5-large | 1 | 3 | 0.71 | 0.78 | +0.07 | 1.4× | 1.6× (+0.2) | 1.2× (-0.2) |
| CNN/DM | t5-small | 0 | 5 | 0.65 | 0.77 | +0.12 | 3.1× | 3.2× (+0.1) | 1.9× (-1.2) |
| CNN/DM | t5-base | 0 | 5 | 0.73 | 0.79 | +0.06 | 3.0× | 2.0× (-1.0) | 1.5× (-1.5) |
| CNN/DM | t5-large | 0 | 3 | 0.74 | 0.79 | +0.05 | 2.2× | 1.5× (-0.7) | 1.2× (-1.0) |
| CNN/DM | t5-small | 1 | 5 | 0.53 | 0.65 | +0.12 | 2.3× | 1.9× (-0.4) | 1.6× (-0.7) |
| CNN/DM | t5-base | 1 | 3 | 0.55 | 0.71 | +0.16 | 2.2× | 1.8× (-0.4) | 1.4× (-0.8) |
| CNN/DM | t5-large | 1 | 3 | 0.56 | 0.72 | +0.16 | 1.7× | 1.4× (-0.3) | 1.1× (-0.6) |

Observed α is shown once because A100 and H200 agree within 0.01 (a few settings differ by 0.01 in the raw sheet).

What we see:

- **α is higher than the paper's in all 12 settings**, by +0.05 to +0.16 (mean +0.10). The gap is largest for summarization at T = 1. The α of the two GPUs match, so α depends on the models and the task, not on the chip. A plausible reason for the gap is that we use the original multi-task T5 checkpoints and not fine-tuned v1.1 checkpoints. We have not tested this. Fine-tuning v1.1 ourselves is listed under future work.
- **Speedup on A100 is close to the paper.** Best case 3.2× against 3.4×, mean 2.1× against 2.4× over the 12 settings (about 88%). Three settings beat the paper: EnDe t5-large at T = 0 and T = 1, and CNN/DM t5-small at T = 0.
- **Speedup on H200 is lower**, best case 2.5× and mean 1.6× (about 66% of the paper), even though α is the same. The cost coefficient `c` goes up on a faster chip (see the maths above), so the draft is relatively more expensive.
- The two GPUs agree on the ranking: a smaller draft gives a bigger speedup, as the paper found, because `c` matters more than α here.

### Table 3: acceptance rate with cheaper or different drafts

The paper's Table 3 reports α for other targets and for very cheap drafts. We cannot use LaMDA or the paper's 97M GPT-like model, so we substituted open models, and the rows below are therefore a looser comparison. Substitutes: `GPT-like (97M)` is `Pythia 1B`, `GPT-like (6M)` is `Pythia 70m`, and `LaMDA (137B / 100M / 2B / 8B)` is `Qwen2.5-32B / 0.5B / 3B / 7B Instruct`. T5-XXL rows use `t5-11b`. Unigram and bigram drafts are n-gram models fitted with `fit_ngram.py`.

| Task | Paper `Mp` | Paper `Mq` | Our `Mp` | Our `Mq` | T | α paper | α ours |
|---|---|---|---|---|---|---|---|
| LM1B | GPT-like (97M) | Unigram | Pythia 1B | Unigram | 0 | 0.03 | 0.15 (+0.12) |
| LM1B | GPT-like (97M) | Bigram | Pythia 1B | Bigram | 0 | 0.05 | 0.34 (+0.29) |
| LM1B | GPT-like (97M) | GPT-like (6M) | Pythia 1B | Pythia 70m | 0 | 0.88 | 0.74 (-0.14) |
| LM1B | GPT-like (97M) | Unigram | Pythia 1B | Unigram | 1 | 0.03 | 0.10 (+0.07) |
| LM1B | GPT-like (97M) | Bigram | Pythia 1B | Bigram | 1 | 0.05 | 0.24 (+0.19) |
| LM1B | GPT-like (97M) | GPT-like (6M) | Pythia 1B | Pythia 70m | 1 | 0.89 | 0.58 (-0.31) |
| EnDe | T5-XXL | Unigram | t5-11b | Unigram | 0 | 0.08 | 0.04 (-0.04) |
| EnDe | T5-XXL | Bigram | t5-11b | Bigram | 0 | 0.20 | 0.14 (-0.06) |
| EnDe | T5-XXL | Unigram | t5-11b | Unigram | 1 | 0.07 | 0.08 (+0.01) |
| EnDe | T5-XXL | Bigram | t5-11b | Bigram | 1 | 0.19 | 0.19 (0.00) |
| CNN/DM | T5-XXL | Unigram | t5-11b | Unigram | 0 | 0.13 | 0.10 (-0.03) |
| CNN/DM | T5-XXL | Bigram | t5-11b | Bigram | 0 | 0.23 | 0.23 (0.00) |
| CNN/DM | T5-XXL | Unigram | t5-11b | Unigram | 1 | 0.08 | 0.08 (0.00) |
| CNN/DM | T5-XXL | Bigram | t5-11b | Bigram | 1 | 0.16 | 0.19 (+0.03) |
| Dialog | LaMDA (137B) | LaMDA (100M) | Qwen2.5-32B Instruct | Qwen2.5-0.5B Instruct | 0 | 0.61 | 0.68 (+0.07) |
| Dialog | LaMDA (137B) | LaMDA (2B) | Qwen2.5-32B Instruct | Qwen2.5-3B Instruct | 0 | 0.71 | 0.77 (+0.06) |
| Dialog | LaMDA (137B) | LaMDA (8B) | Qwen2.5-32B Instruct | Qwen2.5-7B Instruct | 0 | 0.75 | 0.81 (+0.06) |
| Dialog | LaMDA (137B) | LaMDA (100M) | Qwen2.5-32B Instruct | Qwen2.5-0.5B Instruct | 1 | 0.57 | 0.64 (+0.07) |
| Dialog | LaMDA (137B) | LaMDA (2B) | Qwen2.5-32B Instruct | Qwen2.5-3B Instruct | 1 | 0.71 | 0.76 (+0.05) |
| Dialog | LaMDA (137B) | LaMDA (8B) | Qwen2.5-32B Instruct | Qwen2.5-7B Instruct | 1 | 0.74 | 0.79 (+0.05) |

Across the 20 rows the mean α difference is +0.02, with differences between -0.31 and +0.29.

What we see:

- The same ordering as the paper: a cheap n-gram draft accepts few tokens (α from 0.04 to 0.34), a small neural draft accepts many more, and a bigger draft accepts more. Bigram beats unigram.
- The largest gaps come from the GPT-like rows, where the models are not the same. Our n-gram drafts score higher than the paper's on LM1B, and our `Pythia 70m` draft scores lower than the paper's GPT-like 6M. These differences come from different models and data, so we do not read them as a replication failure.
- For the dialog rows the α values sit inside, or just above, the paper's range of 0.57 to 0.75.
- One side experiment: with `Qwen2.5-32B` and `Qwen2.5-0.5B` (γ = 5, T = 0, 100 prompts) the measured speedup is 2.09× with α = 0.68, and `c` is 0.07 (0.28 for the 7B target). The paper's `c` is about 0.02 on TPUs. Only 93 of 100 greedy outputs matched the baseline, where the algorithm should give 100%. The 7B run matched 20 of 20. Our leading guess is bf16 numerics: verification scores several positions in one pass and the baseline scores one, so different kernels can flip the argmax where the top two logits nearly tie. This is a hypothesis, not a confirmed cause. The next step is to rerun the 7B in fp32.

### Beyond the paper: batch size

The paper times batch 1 only. We swept the batch size for EnDe with `t5-small` as the draft (γ = 7, T = 0). α stays flat while the speedup falls, because verification stops being free once the batch is large enough to use the compute that batch 1 leaves idle. The paper reports no batched timings, so the paper column is the batch 1 value, shown for reference only.

| Batch size | α paper | α A100 | α H200 | Speed paper | Speed A100 | Speed H200 |
|---|---|---|---|---|---|---|
| 1 | 0.75 | 0.82 | 0.82 | 3.4× | 2.9× | 2.3× |
| 4 | 0.75 | 0.83 | 0.83 | 3.4× | 1.8× | 1.6× |
| 8 | 0.75 | 0.83 | 0.83 | 3.4× | 1.3× | 1.3× |
| 16 | 0.75 | 0.83 | 0.83 | 3.4× | 1.1× | 1.2× |
| 32 | 0.75 | out of memory | 0.83 | 3.4× | out of memory | 1.1× |

The batch 1 row here is a separate run from Table 2, hence α 0.82 and not 0.84. Plots are in `src/plots/`.

### Reception and what we noticed

- ICML 2023 did not publish peer reviews, so there is no public review to compare against.
- Draft and target must share one tokenizer. With different vocabularies the two distributions cannot be compared token by token.
- Output that is more diverse gives a lower α. Factual text ("Berlin" and "Berlin") is easy to match, creative text is not. The paper's lenience parameter trades exactness for a higher α and speed, but then the output is no longer exactly the target's distribution.
- Limitations: timed at batch 1 only in the paper, a shared vocabulary is required, and the draft model costs extra memory.

### Follow-up work we looked at

EAGLE (drafts hidden features instead of tokens, 2.7 to 3.5× faster, lossless), reward-guided speculative decoding, DSpark (drafts a whole block in one pass) and Spec-VLA (speculative decoding for robot actions). Each changes one part of the draft-verify loop or moves it to a new domain. Our own ideas not yet done: fine-tune T5 v1.1 for a closer match to the paper, other hardware and sharded setups, a GeGLU-versus-ReLU comparison, and a seed study of two groups of five identical runs to check reproducibility.

## How we judge success

- The acceptance rates we measure land close to the paper's. Table 2: ours are 0.05 to 0.16 higher (mean +0.10). Table 3: mean difference +0.02.
- The speedups are in the same ballpark, and agree with the theoretical formula given the measured α and c. On A100 the mean is 88% of the paper's, and on H200 66%. On the one run we worked through by hand the formula gives 3.04× against 3.04× measured.
- The distribution check passes: under greedy decoding all 302 translation outputs of that run were identical to plain autoregressive decoding. The one exception we know of is the 32B bf16 run described above, which is not yet explained.
- Everything is reproducible from a single config, so someone else can rerun it.

## Layout

- `src/speculative_decoding/`: the algorithm, the runners and the evaluation code.
- `evaluate.py`: measures the acceptance rate and speedup; `fit_ngram.py` fits the n-gram drafts.
- `src/plots/`: plots of the results (install with `uv sync --group plots`, plus your `--extra`).
- `k8s/` and `scripts/`: the cluster jobs.
- `tests/`: run with `pytest`.

## Notes

We are writing this for my own understanding as much as for reproduction, so I'll keep the implementation simple and well commented over fast and clever.
