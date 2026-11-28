<div align="center">

# Hide&Seek

### Adversarial Watermarking of LLM Outputs via Multi-Strategy Zero-Sum Reinforcement Learning

*A generator hides a watermark in its own text. A detector without the key tries to find it. Both learn with PPO.*

![status](https://img.shields.io/badge/status-research%20log-1F2A44)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.0-EE4C2C?logo=pytorch&logoColor=white)
![models](https://img.shields.io/badge/models-GPT--2%20%2B%20DistilBERT-1B7F79)
![runs](https://img.shields.io/badge/runs-16-D9822B)
![evidence](https://img.shields.io/badge/evidence-single--seed-B23A48)

[Overview](#overview) | [Results](#headline-results) | [Method](#method) | [Study](#what-the-sixteen-runs-showed) | [Run 16](#run-16-the-consolidated-run) | [Limitations](#limitations) | [Reproduce](#reproducing) | [Layout](#repository-layout)

</div>

---

## Overview

Can a language model learn to hide a watermark in its own text from a second model that is learning to find it?

We built that game from two reinforcement-learning agents and ran it sixteen times. For fifteen runs the detector did not learn. This repository documents **why**, through a sequence of controlled experiments, and what finally made the detector learn.

It is a **research log as much as a codebase**: every run has a README written at the time and never rewritten with hindsight, including the explanations that later turned out to be wrong.

> **Scope.** The watermarks here are simple, fixed token-bias schemes of our own design. They are not the algorithm of Kirchenbauer et al. (2023), and nothing here is a claim about watermarking in general. **All results are single-seed.**

## Headline results

Run 16, evaluated on 400 fresh held-out episodes (A uniformly random, B greedy):

| Metric | Result | Baseline |
|---|---|---|
| Type accuracy | **0.560** | chance 0.25; shuffled-prediction 0.242 |
| Mean span IoU | **0.599** | best fixed window 0.316; full-text span 0.217 |
| Recall by type | token 0.89, positional 0.81, semantic 0.61, **syntactic 0.00** | none |
| Accuracy by intensity (0.3 / 0.6 / 1.0) | 0.40 / 0.62 / 0.67 | none |
| Fluency | median perplexity 22-29, unique-token ratio about 0.72 | none |

The detector beats chance on **three of the four** watermark types. The fourth, syntactic, is neither played by the generator nor detected (see [the open problem](#the-open-problem)).

## Method

### The game

| | **Agent A** (watermarker) | **Agent B** (detector) |
|---|---|---|
| Model | GPT-2 with a policy head and a watermark logits processor | DistilBERT with a 4-class type head and span start/end heads |
| Sees | first 100 characters of a WikiText-2 paragraph | only the finished text |
| Chooses | a type (token, syntactic, semantic, positional), an intensity (0.3, 0.6, 1.0), a window start (generated token 8, 36, 60) | a type and a span |
| Updated by | PPO, every episode | PPO, in batches of 8 (Run 16 adds a supervised loss) |

```mermaid
flowchart LR
    P["Prompt<br/>(100 chars, WikiText-2)"] --> A["Agent A<br/>type, intensity, position"]
    A --> W["GPT-2 generates 80 tokens<br/>bias added in a 17-token window"]
    W --> T["Text"]
    T --> B["Agent B<br/>type + span"]
    B --> R["Rewards<br/>type, IoU, fluency, novelty"]
    R -. PPO .-> A
    R -. PPO .-> B
```

### Rewards

| Agent | Reward | Clipped to |
|---|---|---|
| B | `2.0 * IoU + 0.3 * [type correct]` | [-2, 2] |
| A | `+1.5` if B misses (IoU < 0.1 and wrong), `-2.0 * IoU`, `-0.3` if B is right, `-0.3 * max(0, PPL - 200) / 200`, `+0.5 * novelty` | [-3, 3] |

The game is only approximately zero-sum, because A has extra terms. An **exploration floor** replaces A's choice with a uniform one if a single strategy exceeds 70% of its last 20 choices.

### The four watermarks

| Version | Type | What it does |
|---|---|---|
| **v1** (Runs 01-15) | positional | adds one constant to every logit (a softmax no-op) |
| | token | a fresh random 25% of the vocabulary each step, no key |
| | syntactic | +1.5 x intensity on token ids 100-199 |
| | semantic | +1.0 x intensity on ids 1010-4009 |
| **v2** (Run 16) | token | fixed random 20% of the vocabulary, base bias 2.0 |
| | syntactic | function words and punctuation, base 1.2 |
| | semantic | fixed random 10% of content words, base 2.0 |
| | positional | another 10% of content words; bias ramps up across the window, base 2.5 |

v2 sets are key-seeded, fixed and mutually disjoint. The bias is `base * strength * intensity`. B is never given the key.

## What the sixteen runs showed

| Stage | Finding |
|---|---|
| **Runs 01-11** | B's PPO update had zero expected gradient: an action was re-sampled and used as both old and new policy, with a non-negative reward and no baseline. A was playing a detector that could not learn. Fixed in Run 12. |
| **Runs 12-15** | With the update fixed, B still stayed at chance (24.8% in Run 14, 20.4% in Run 15) or collapsed to one class. |
| **Q1-Q5** | Five controlled experiments isolating suspected causes (below). |
| **Run 16** | Every lesson applied at once; the detector beats chance on three of four types. |

### The five follow-up experiments

| | Question | Answer |
|---|---|---|
| **Q1** | Can the v1 watermarks be detected at all? | No learned detector beat chance. Positional is a softmax no-op, token re-draws an unkeyed list each step, syntactic is too weak, semantic is visible only to an oracle that knows the ids. A planted-signal control was learnable, so the pipeline itself works. |
| **Q2** | Why does B collapse? | With no learnable signal, RL on raw features collapses to one class by about episode 500, even on shuffled labels. Raw features are nearly identical across texts (mean cosine 0.74). Standardising removes the collapse. *Caveat: the raw test changed standardisation and pooling together.* |
| **Q3** | What caused the early perplexity explosions? | *Partly answered.* Training A's backbone without an anchor produced word salad at a median perplexity of only 28; training-time perplexity is computed by A's own drifting model, which may be why it was missed. An anchor kept text coherent but A stopped choosing semantic. The explosions of about 7,000-10,000 were **not reproduced** and remain unexplained. |
| **Q4** | Does the strategy-history fix prevent A's strategy collapse? | Yes. With the legacy bug, A used only positional and syntactic and one strategy held up to 80%; fixed, all four were used and none exceeded 50%. |
| **Q5** | Was Run 01's perplexity of about 1 a degenerate start? | Yes, from rare repetitive samples, not short texts. |

## Run 16: the consolidated run

| Change | Why |
|---|---|
| **v2 watermarks** | Q1: v1 carried no learnable signal. |
| **Gate before training** (`experiments/gate_watermarks.py`) | Measure detectability and fluency cost on real GPT-2 text instead of assuming them. |
| **Frozen A backbone** | Q3: an unanchored backbone degrades text. |
| **Standardised B features** | Q2: raw features collapsed RL. |
| **1500-episode supervised warm-up**, then 4500 game episodes (PPO plus supervised loss) | Q2: supervision did not collapse. The run aborts if greedy accuracy is below 0.40 after warm-up. |
| **Span off-by-one fixed** | B's end index was inclusive; the truth was exclusive. |
| **400-episode held-out evaluation** | Training curves against a moving opponent are not a measurement. |

**The gate.** A bag-of-words classifier with 5-fold cross-validation must recover the watermark type from real text. Four-class accuracy at strengths 1 / 2 / 3 / 4 was 0.279 / 0.430 / 0.554 / 0.687 (chance 0.25). Strength 4 was chosen, with perplexity at most 1.41 times plain text. Strength 3 was inconclusive: a NaN from one-token texts made the check fail by mistake, and this was fixed afterwards.

**Pre-registered criteria.** Of nine criteria fixed before the run, 1, 2, 3, 4, 6, 7 and 9 passed; criterion 5 (recall at least 0.25 for every class) failed; criterion 8 (all four strategies chosen at least 5%) partly failed.

### The open problem

A chose the syntactic type in **0 of 179** logged game episodes, from the very first window (cause unverified), so B saw no syntactic examples during the game phase. In evaluation, 84 of 110 syntactic samples were called positional. Whether B forgot the class or never learned it cannot be separated, because no end-of-warm-up checkpoint was kept. The signal does exist: the gate's classifier recognised syntactic 69% of the time at the same strength.

## Lessons

1. Verify that each agent learns alone, and that the watermark is detectable by a supervised probe, **before** any RL.
2. Report every metric against its trivial baseline (class prior, shuffled predictions, full-text span, best fixed window). Perplexity cannot see repetition; track the unique-token ratio too.
3. Never train a backbone on an RL reward without an anchor.
4. Write explanations as hypotheses until a run isolates them. Several of our own were wrong, and the old READMEs are kept unchanged on purpose.

## Limitations

- Every condition is a **single seed**; the 400-episode evaluation gives roughly +/-0.05 on accuracy.
- Run 16 trains B with a supervised loss in addition to PPO, so it is **not a pure-RL result**.
- The A-side experiments used a random B.
- The watermarks are our own schemes and were **not tested for robustness** (paraphrasing, editing, other models).
- The gate shows v2 is separable by a simple classifier, so success shows *learnability*, not real-world security.

## Reproducing

Developed on the Kaggle free tier (2 x T4). Workflow: edit locally, push, `git pull` in the notebook.

```bash
pip install -r requirements.txt
python tests/smoke_trainer.py     # tiny-model smoke test
python train.py                   # full training
```

The exact Run 16 sequence (gate, set `wm_strength` in `config.py`, smoke test, launch, poll, read `final_eval.json`) is in [`runs/run_16/README.md`](runs/run_16/README.md) and [`README_EXPERIMENTS.md`](README_EXPERIMENTS.md).

> **Practical notes.** Run long jobs as detached background processes: interrupting a notebook cell can kill child processes that share its process group. The experiment runs save no checkpoints, so an interrupted run restarts from zero.

## Repository layout

```
agents/              agent_a.py, agent_b.py
environment/         watermark_env.py, watermark_types.py (v1), watermark_v2.py (v2)
rewards/             reward functions
experiments/         gen_dataset.py, gate_watermarks.py, analyse_oracles.py, probe_classifiers.py,
                     exp2_b_learning.py, run_cfg.py, summarise_a_runs.py
tests/               test_watermark_v2.py, sim_detectability.py, make_tiny_models.py, smoke_trainer.py
runs/run_01 .. run_16/   one README per run, written at the time
config.py, train.py
```

| Document | Contents |
|---|---|
| [`runs/run_XX/README.md`](runs/) | Design and result of each run, written at the time |
| [`retrospect.md`](retrospect.md) | Retrospective of Runs 01-15, including where our own write-ups were wrong |
| [`EXPERIMENT_RESULTS.md`](EXPERIMENT_RESULTS.md) | Methods, results and caveats for Q1-Q5 |
| [`WATERMARK_ANALYSIS.md`](WATERMARK_ANALYSIS.md) | How each watermark works, how it changed, why v1 could not work |
| [`README_EXPERIMENTS.md`](README_EXPERIMENTS.md) | How to run the experiments |

## Background and references

- J. Kirchenbauer et al., *A Watermark for Large Language Models*, ICML 2023 (arXiv:2301.10226). Our schemes are simpler and are not this algorithm.
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, 2017 (arXiv:1707.06347).
- I. Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014.
- A. Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019.
- V. Sanh et al., *DistilBERT, a distilled version of BERT*, 2019 (arXiv:1910.01108).
- S. Merity et al., *Pointer Sentinel Mixture Models* (WikiText), 2016 (arXiv:1609.07843).

## Authors

Shaurya Jain (Birla Institute of Technology and Science Pilani, K.K. Birla Goa Campus). If you use this work, please cite the repository: `github.com/tyrobro/hideandseek`.