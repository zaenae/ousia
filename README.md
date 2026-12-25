# Ousia: does RL post-training change form or substance?

**Zain Ahmed (zaenae)**

## Abstract

Reinforcement learning with verifiable rewards (RLVR) gives large gains on tasks with checkable answers,
and recent work shows those gains can come from updates as small as 13 parameters (Morris et al., 2026).
One explanation is that RL mostly teaches the model to *present* answers it could already produce.
This is hard to test on math benchmarks, where answer format and correctness are scored together.
We build a structured extraction task where the two are scored separately: **format** (is the reply
strictly valid JSON in the required schema) and **skill** (are the extracted values right, read leniently
from whatever the model wrote). We train Qwen2.5-3B-Instruct with GRPO and with supervised fine-tuning
across update sizes from 13 parameters to ~120M, with 3 seeds each, and score 3,000 held-out documents,
half of them in layouts never seen in training.

**Status: experiments not run yet.** The code, data and plan are final; this section will report only
the measured numbers.

## 1. Question

If RL on a 3B model raises the task score, how much of the gain is format and how much is skill, and
does that split depend on how many parameters are trained?

Three outcomes are possible, and the setup is built to tell them apart:

| if we see | it means |
|---|---|
| format rises, lenient skill flat, format-only reward matches the full reward | RL taught presentation |
| lenient skill rises, more on unseen layouts than the format-only control | RL taught extraction |
| tiny adapters fix format, only larger ones move skill | the two need different capacity |

## 2. Task and data

Synthetic invoices (`data.py`) with six fields: seller, buyer, invoice date, due date, total due,
currency. Every document is generated from known facts, so the ground truth is exact. The documents
are built to be hard in ways that need reading, not pattern matching:

- decoy companies (ship-to address, a factoring company in "remit to")
- several dates (order, delivery, invoice), with due dates sometimes given only as "Net 30"
- the amount owed after deposits and discounts, next to a decoy "invoice total"; in 40% of documents it must be computed
- seven currencies written as symbols, codes or not at all, with decimal commas for EUR and CHF
- five date styles, including DD/MM vs MM/DD with a hint in the text

| split | docs | layouts | used for |
|---|---|---|---|
| train | 7,500 | A, B, C | training (same size as GSM8K train) |
| val | 500 | A, B, C | picking the learning rate |
| test_seen | 1,500 | A, B, C | final numbers |
| test_unseen | 1,500 | D (forwarded email), E (totals first) | final numbers, layouts never trained on |

Splits come from fixed seeds and share no documents (checked in `test_core.py`).

## 3. Scoring

`score.py` gives every reply two scores.

- **format** (0/1): the whole reply parses as one JSON object, with exactly the six keys, ISO dates,
  a numeric total and a three-letter currency code. A code fence or a sentence before the JSON fails.
- **skill** (0-1): the share of fields that are right after pulling the first JSON object out of the
  reply and normalizing it (company suffixes, date formats, `1.234,50`, `£`). A fenced reply with
  correct values gets full skill and zero format.

The training **reward** is format × strict field accuracy: zero unless the reply is clean, then the
share of fields that are exactly right. The `--reward format` control gives 1 for any clean reply,
whatever its values.

## 4. Methods

**Model.** Qwen2.5-3B-Instruct, the model TinyLoRA used for its ablations, in fp16 (Kaggle T4s have no bf16).
Trained weights are kept in fp32.

**Update sizes.**

| adapter | what trains | trainable params |
|---|---|---|
| `tiny-u13-tied` | TinyLoRA, u=13, r=2, one vector shared by all 252 projections | 13 |
| `tiny-u13` | TinyLoRA, u=13, r=2, one vector per projection | 3,276 |
| `lora-r1` | LoRA rank 1 on all attention and MLP projections, alpha 32 (`lora.py`) | ~1.9M |
| `lora-r64` | LoRA rank 64 on the same | ~120M |

TinyLoRA (`tinylora.py`) follows the paper: W' = W + U Σ (Σᵢ vᵢ Pᵢ) Vᵀ, with U, Σ, V the top-2 SVD of the
frozen weight, P a fixed random tensor, and v starting at zero, so training starts from the untrained model.

**GRPO** (`train.py`). For each document, sample 4 replies at temperature 1. Advantage is the reward minus
the group mean, divided by the group std. Loss is −advantage × log-prob, summed over reply tokens and
divided by the batch's token count. 32 documents per step, one pass over the 7,500 documents (234 steps),
no KL penalty. As in the TinyLoRA GSM8K setup, each batch gets one gradient step, so the policy ratio is
1 and no clipping is needed. Gradients are clipped to norm 1. AdamW, constant learning rate.

**SFT.** Same documents, same adapters, same steps, trained on the correct JSON answer.

**Divergence.** If a learning rate pushes the fp16 model to inf/nan during sampling, training stops there
and the run is scored as it is, so a bad learning rate loses the sweep instead of crashing it.

**Format-only control (dropped).** The plan included GRPO runs rewarded for clean JSON alone. The untrained
3B model is already clean ~99% of the time, so that reward is 1 for nearly every sample, the group advantage
is zero and the runs cannot learn. They were removed before any were run.

**Learning rate.** For each method and adapter, learning rates are tried on 800 training documents
and scored on val: five per adapter (TinyLoRA 1e-4 to 1e-1, LoRA 1e-6 to 1e-3). The first sweep used three,
and for every adapter the best one sat at the top of the grid, so the grid was extended upward until a
larger rate did worse. The best one is then run with seeds 0, 1 and 2 on the full data. Test splits are
never used for picking.

**Evaluation.** Greedy decoding, 128 new tokens, all 3,500 val and test documents.

**Statistics.** Each setup is compared with the untrained model on the same documents. Per-document scores
are averaged over the 3 seeds, and the 95% interval is a bootstrap over documents (2,000 resamples).
Seed-to-seed spread is reported separately.

## 5. Pilot measurement

GRPO only learns if some sampled replies earn reward. Sampling the untrained models at temperature 1
on 12 training documents, 8 samples each (96 replies, so a rough number):

| model | strictly valid replies | documents with ≥1 valid reply out of 8 |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 8% | 5 / 12 |
| Qwen2.5-1.5B-Instruct | 24% | 9 / 12 |

Greedy replies from both models were wrapped in ```` ```json ```` fences with dates like `2026.01.03`,
so their greedy format score is 0.

The untrained 3B model (greedy, full splits) is already almost always clean:

| split | format | skill |
|---|---|---|
| val (500) | 0.996 | 0.831 |
| test_seen (1,500) | 0.991 | 0.832 |
| test_unseen (1,500) | 0.981 | 0.735 |

So at 3B, format leaves at most ~1-2 points to gain, and any larger improvement has to come from skill.

## 6. Results

Not run yet. `python analyze.py` writes `results/results.md` and the figures in `figures/`.

## 7. Limitations

- The documents are synthetic. That is what makes exact scoring possible, but the results show what RL
  does on this task, not on real invoices.
- One model family at one size.
- One pass over the data, not the paper's three, to fit the Kaggle budget.
- Three learning rates per setup, not the paper's seven.

## Reproduce

```
pip install -r requirements.txt
python -m pytest -q test_core.py
python experiments.py --dry      # list every run
python experiments.py --hours 10 # run on two gpus, resumable
python analyze.py
```

On Kaggle, open `kaggle.ipynb` with GPU T4 x2 and internet on. The full plan is 55 runs (1 baseline,
24 sweep, 24 main, 6 control) and takes several sessions. Finished runs are skipped, so each session
continues the last one.

| file | what it does |
|---|---|
| `data.py` | invoice generator and splits |
| `score.py` | format, skill and reward |
| `prompt.py` | the instruction and chat template |
| `tinylora.py` | TinyLoRA layers |
| `train.py` | one GRPO or SFT run, then evaluation |
| `evaluate.py` | greedy scoring of a split |
| `experiments.py` | the run plan and the two-gpu scheduler |
| `analyze.py` | tables, intervals and figures |

## References

- Morris et al. *Learning to Reason in 13 Parameters.* arXiv:2602.04118, 2026.
- Shao et al. *DeepSeekMath* (GRPO). arXiv:2402.03300, 2024.
- Hu et al. *LoRA.* arXiv:2106.09685, 2021.
- Bałazy et al. *LoRA-XS.* arXiv:2405.17604, 2024.
- Yue et al. *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?* arXiv:2504.13837, 2025.
