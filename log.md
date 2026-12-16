# Research Log

## Research question
Do task-conditioned subspaces let us extract smaller models from a large LLM
that keep a task's ability better than generic compression of the same size?

## Plan
1. Baselines (Qwen2.5-0.5B on GSM8K and WikiText)
2. Subspace overlap, math vs general
3. Component ablation
4. Build and evaluate compressed children
5. Write paper

## Entries

### 2026-11-29
- Created repo and log.
  
### 2026-11-29 (Part 2)
- Loaded Qwen2.5-0.5B in Colab on a T4. 494M parameters.
- Test question answered:
- ```
Question: Tom has 5 apples and buys 7 more. How many apples does he have?
Answer: Step-by-step reasoning process: Tom has 5 apples and buys 7 more. He has 5 + 7 = 12 apples.
So the answer is 12.

Question: A train 100 m long running at 72 kmph crosses a platform in 

```
### 2026-11-29 (Part 3)
- GSM8K loaded (7473 train / 1319 test).
- WikiText failed with the name "wikitext" (HfUriError); fixed by using "Salesforce/wikitext".


### 2026-11-29 (Part 3, done)
- GSM8K: 7473 train / 1319 test. WikiText-2: 36718 / 3760 / 4358.
- Next: write the answer-extraction functions for the GSM8K evaluator.


### 2026-11-29 (Part 4, done)
- Wrote extract_gold, extract_pred, is_correct. All 4 test strings passed.
- Next: build the few-shot prompt and run a 20-question trial.


### 2026-11-29 (Part 5)
- Few-shot (4-shot) trial on 20 GSM8K test questions: 6/20 correct (30%).
- Next: inspect raw outputs of wrong answers to check for extractor errors.

### 2026-11-29 (Part 5, check)
- Inspected 5 wrong answers: 4 were real model errors, 1 (Q8) was truncated at 200 tokens and fell back to the wrong number.
- Fix: max_new_tokens=400, stop strings ["Question:", "You are an AI"], and a counter for outputs without "answer is".
- Rule: report the no-marker count for every model evaluated.

### 2026-11-29 (Part 5, fixed)
- After fix: 6/20 correct, 0 outputs without "answer is". Extractor now behaves.
- Next: batched evaluation function that saves results, test on 100 questions, then full 1319.

### 2026-11-29 (Part 6)
- Batched evaluator (bs=16) on 100 test questions: 35/100 correct, 72s total (~16 min estimated for 1319).
- 3 outputs without "answer is": inspecting before full run.

### 2026-11-29 (Part 6, done)
- 100-question trial: 35/100, 3 without marker (2 loops, 1 wording difference). All 3 were wrong answers regardless of extraction.
- Metrics to report for every model: accuracy, no-marker count, hit-limit count.
- Next: full baseline run, saved to Google Drive.

### 2026-11-29 (Part 7, baseline done)
- Qwen2.5-0.5B, 4-shot GSM8K, full test set: 480/1319 = 36.4% (95% CI about +/-2.6pp).
- 52 outputs without "answer is", 41 hit token limit. Runtime ~17.5 min.
- Saved: Drive/task_subspace/baseline_qwen05b.json
- Protocol FIXED: 4-shot prompt (train examples 0-3), bs=16, max_new_tokens=400, stop strings, greedy decoding. Do not change.
- Next: perplexity baselines (math text, WikiText).

### 2026-11-29 (Part 8, Step 2 complete)
- Baseline perplexity (512-token chunks, test splits): math 4.72, WikiText 16.89.
- BASELINES (Qwen2.5-0.5B): GSM8K 36.4% | no-marker 52 | hit-limit 41 | ppl math 4.72 | ppl wiki 16.89
- Next: Step 3, subspace overlap (does math use different directions than general text?).


### 2026-11-29 (idea)
- Qwen was heavily trained on math, so overlap may be high for that reason. Repeat Step 3 on other models: Pythia, SmolLM2, GPT-2, and Qwen2.5-Math-1.5B vs Qwen2.5-1.5B (base vs math-trained pair).
- Check each model's license/access before use.

### 2026-11-30 (Part 10)
- Covariances for math_A, math_B, wiki_A, wiki_B collected (first token skipped, mean-centered), saved to Drive: subspaces_qwen05b.pt
- Dims for 90% variance (math_A): L0 255, L6 166, L12 215, L18 379, L24 414 (of 896). Top-1 share up to 0.44 at L6 (likely a dominant shared direction).
- Next: overlap between math and wiki subspaces with controls.

### 2026-11-30 (Part 11)
- Overlap (Qwen2.5-0.5B): math-math 0.93-0.99, wiki-wiki 0.74-0.94 (ceilings); math-wiki ~0.35-0.5 (k=16,64), ~0.5-0.74 (k=256); chance 0.02/0.07/0.29. Both math-wiki replicates agree.
- Lowest overlap in late layers (17-23); k=1 overlap = 1.0 at L6, L12 (shared dominant direction).
- Caveat: math differs from wiki in format/vocabulary too. Need a third-domain control, then the functional test (project to math subspace, check GSM8K/perplexity).

### 2026-11-30 (Part 12, control domain)
- TinyStories control: story-wiki overlap (0.40 at k=16, L12) ~ math-wiki (0.365); story-math lowest (0.27). Overlap gap is generic across domains, not math-specific.
- Reframe: "domain-conditioned subspaces exist" (supported); "math has special subspace" (not shown by overlap alone).
- Next: functional test - project to math vs wiki vs random subspace, check perplexity.

### 2026-11-30 (Part 13, functional test)
- Projected residual stream (layers 1-23, first token untouched) to k=256 of 896. Sanity k=896 matches baseline (4.95/16.83 vs 4.94/16.84).
- Math ppl: math basis 25, wiki basis 145, random 4662. Wiki ppl: math basis 1853, wiki basis 134, random 86271.
- Math basis keeps math much better than wiki basis, but breaks general text (specialization). All bases still hurt a lot at k=256.
- Caveat: wiki is a broader domain, so not a fair "general" baseline. Next: sweep k, add a mixed-domain basis.

### 2026-11-30 (plan, later experiments)
- Claim A: math-wiki overlap gap (relative to same-domain ceiling) grows with model size. Test: Qwen2.5 0.5B -> 1.5B -> larger. Use k as fraction of d_model; chance = k/d.
- Claim B: a training-free math child of model M at size S beats natively trained models of size >= S on GSM8K. Comparison models to be chosen BEFORE running, including strong ones.
- Status: only 0.5B done. At k=256, child perplexity is ~5x baseline on math. Claim B unsupported so far.
- Also: repeat on other model families (Pythia, SmolLM2, GPT-2, Qwen2.5-Math vs base).

### 2026-11-30 (SliceGPT relation)
- Our Part 13 = SliceGPT-style PCA projection, but simulated (no parameters removed) and domain-conditioned. Generic basis (mixed) comes in Part 14.
- Novelty = domain-conditioned calibration; SliceGPT uses generic calibration. Need to read its method (RMSNorm conversion, skip-connection matrices) before real slicing.


### 2026-11-30 (Part 14, sweep)
- Math ppl on math (full model 4.94): math basis vs mixed basis: k=128 225 vs 105 | 256 25.1 vs 31.3 | 384 10.7 vs 12.5 | 512 6.9 vs 7.4 | 640 5.68 vs 5.77 | 768 5.27 vs 5.25. Wiki basis much worse on math (e.g. 145 at k=256).
- Math basis beats mixed modestly at k=256-512 (~6-20%), ties at k>=640, loses at k=128 (unexplained).
- Math basis hurts wiki: 33.5 at k=768 vs 16.84 full (mixed: 21.4).
- Caveats: mixed had 43 math chunks vs 128 for math basis (unequal data), one model/seed, perplexity not accuracy. Hook's first-token exemption will break generation; fix before GSM8K accuracy test.
- Next: Part 15 fair control (generic basis with equal math data).

### 2026-11-30 (Part 15, fair control)
- Generic basis with equal math data (mixed_big: 128 math + 128 wiki + 128 stories) vs math basis, math ppl: k=256 25.14 vs 29.36 | 384 10.74 vs 11.86 | 512 6.90 vs 7.18 | 640 5.68 vs 5.76.
- About 1/3 of the earlier edge was extra math data; the rest (domain focus) is real but small (~20-25 dims of 896, by rough interpolation).
- Not yet shown: significance (eval was 64 chunks, one calibration sample), accuracy (GSM8K), and larger models.

### 2026-11-30 (Part 16, significance)
- Full math test set (414 chunks), paired per-chunk, math basis vs equal-data generic basis, loss gap (nats/token, 95% CI of eval sampling only): k=256 0.182+/-0.021 | 384 0.116+/-0.014 | 512 0.059+/-0.011 | 640 0.026+/-0.008. Perplexity 17%/11%/6%/2.5% lower.
- Correction: earlier 64-chunk eval suggested a tie at k=640; full eval shows small real gap.
- Not covered: calibration-sample variance, accuracy on GSM8K, other models. Baseline math ppl on full test set 4.72.
- Next: replicate with disjoint calibration set (the _B sets).

### 2026-11-30 (Part 17, replication)
- Disjoint calibration sets (A vs B), math ppl: k=256 math 24.07/24.37, generic 28.86/30.51 | k=384 10.17/10.32 vs 11.42/11.79 | k=512 6.50/6.43 vs 6.90/6.99. Loss gaps A/B: 0.182/0.225, 0.116/0.134, 0.059/0.083.
- Math basis stable across samples; generic basis varies more (gap size partly depends on generic baseline quality). "Generic" = one mixture (1/3 each math, wiki, stories); try other mixtures.
- Still perplexity only, one model. Limitation to disclose: first-token exemption in the simulation; real slicing cannot exempt a token. Test without exemption later.
- Next: GSM8K accuracy under projection (need generation-safe hook).

### 2026-11-30 (Part 18, generation-safe hook)
- Hook exempts only first real token of each prompt, prompt pass only; all generated tokens projected.
- Sanity: k=896 gives 14/16 identical outputs to baseline, 3/16 correct in both. k=128 gives broken output (hook is active in generation).
- Next: GSM8K accuracy at k=640 for math basis vs generic basis (mixed_big), pilot then full.


### 2026-11-30 (Part 19, accuracy pilot)
- GSM8K first 160 questions, k=640: math basis 35/160 (21.9%), generic mixed_big 23/160 (14.4%). Paired: 18 vs 6 discordant, p=0.023. Diff ~7.5pp (rough 95% CI 1.5-13.5).
- No-marker/hit-limit: 7/7 (math) and 5/5 (generic). Runtime 144s / 125s per 160 (~20 min per full run).
- Pilot only; one k; perplexity gap there was only 2.5%, accuracy gap larger.
- Next: full 1319 for both at k=640; baseline on same questions; then k=768 and 512.


### 2026-11-30 (Part 20, full accuracy runs, k=640)
- GSM8K full test: math basis 301/1319 (22.8%), generic mixed_big 210/1319 (15.9%), unmodified 480/1319 (36.4%).
- Paired: 163 vs 72 discordant, p<0.001; diff 6.9pp (95% CI ~4.7-9.2). Pilot (7.5pp) replicated.
- Hit limit: math 59, generic 39, unmodified 41. Math child loops more (4.5% vs 3.0%).
- Perplexity gap at k=640 only 2.5% but accuracy gap large (hypothesis: errors compound in multi-step reasoning, untested).
- Open: other k, real slicing (no first-token exemption), SliceGPT baseline, other models, out-of-distribution math data.


### 2026-11-30 (Part 21, accuracy at k=768 and 512)
- GSM8K full test. k=768: math 398 (30.2%) vs generic 342 (25.9%), paired 154/98 p=0.001. k=512: math 193 (14.6%) vs generic 62 (4.7%), paired 162/31 p<0.001. (k=640: 301 vs 210; unmodified 480.)
- Gap grows as k shrinks: 4.3 / 6.9 / 9.9 pp. Fraction of full accuracy kept (math/generic): 83/71, 63/44, 40/13 %.
- ANOMALY: hit-limit counts at k=768 are 1126 (math) and 737 (generic) vs 59 at k=640 and 41 unmodified; no-marker counts low (36, 48). Guess: model answers then fails to stop (stop strings not matched). Unverified. Checking raw outputs.
- Still simulated (no weights removed, first token exempt); one model; in-distribution.

### 2026-12-05 (k=768 anomaly resolved)
- Hit-limit at k=768 (1126/737) was post-answer junk ("You are an expert...", "You are to find..."), not loops. Stop string "You are an AI" did not match these variants. First "answer is" is before the junk, so accuracy is unaffected.
- Failure metric from now on: no-marker count (not hit-limit).
- New runs: add "\nYou are" to stop_strings. Old results not rerun (greedy text identical up to the stop).
- Main figure made (accuracy vs k, 3 points + unmodified). TODO: error bars (+/-2.6pp), label k=896 as unmodified, maybe k=384.


### 2026-12-05 (SliceGPT read)
- Computational invariance: orthogonal Q inserted in the residual stream; RMSNorm(XQ)Q^T = RMSNorm(X) (Eq 2), so Q can be absorbed into W_embd, W_in, W_out, W_head (Eq 3-7). PCA choice of Q lets us delete low-variance rows/columns.
- Per-block Q needs skip-connection matrices Q_{l-1}^T Q_l (also sliced).
- Our simulation differs: centered vs uncentered stats, first token exempt vs included, per-layer PCA on original net. Paper notes small (<=13B) models prune worse than dense small models.
- Next: Part 22 (faithful simulation: uncentered, first token included, no mean), then real slicing.


### 2026-12-05 (Part 22, faithful simulation)
- Uncentered second moment, first token included, no mean, no exemption. Math ppl (full model 4.72): k=768 math 4.98 / generic 5.02 | k=640 5.39 / 5.59 | k=512 6.67 / 7.13.
- Old gaps (nats): 0.026 (k=640), 0.060 (k=512). New: 0.036, 0.067. Math basis still better at every k; gap did not shrink. No error bars on old-vs-new difference.
- Still not projected: embedding output, last block. Accuracy not re-measured with this hook. Still no real weight removal.

### 2026-12-05 (Part 23 prep)
- Algebra checked in numpy float64 on a toy Qwen-like model: fold diff 7e-15, fold+rotate 4e-14; control (final norm scale not folded) 4.6. 
- Rules (HF layout [out,in]): fold norm scale into columns of q,k,v / gate,up / lm_head (untie head first). Rotate: embed, q,k,v,gate,up,head -> W @ Q ; o,down -> Q^T @ W; biases unchanged.
- Next: run the staged test on the real Qwen2.5-0.5B (fp32), then choose Q from PCA per layer, add skip-connection matrices, and slice.

### 2026-12-05 (Part 23, invariance verified on Qwen2.5-0.5B, fp32)
- After folding norm scales: max logit diff 2.8e-4, mean 1.0e-5, argmax agree 1.0000, ppl 5.5649 = ref.
- After random rotation: max 1.6e-3, mean 1.7e-5, argmax agree 1.0000, ppl 5.5649 = ref. (logit std 3.36)
- Conclusion: fold/rotate code is correct. Next: own forward pass from a weight dict (needed for per-block Q + skip matrices), then PCA + slicing.

### 2026-12-05 (Part 24, own forward pass verified)
- Own forward over weight dict (RMSNorm, GQA, RoPE theta=1e6, gated MLP, optional skip matrices Sa/Sm) vs HF fp32: max diff 2.97e-4, mean 1.1e-5, argmax agree 1.0000, ppl 5.5649 = ref.
- Config: nh=14, nkv=2, hd=64, eps=1e-6.
- Next: Part 25 = a different random Q at each of 49 residual-stream frames, with skip matrices, at full width.

### 2026-12-05 (Part 25, folded test)
- OOM cause: stale 4-chunk logits (2 x 1.16 GiB) + failed-cell variables kept alive by Jupyter + two fp32 model copies. Fixed by deleting and sys.last_* reset; now 4.68 GiB in use.
- Folded own-forward vs ref (2 chunks): max diff 2.66e-4, mean 9.8e-6, argmax 1.0000, ppl 7.1589 = ref.
- Next: 49-frame random rotation with skip matrices (rotate_dict).


### 2026-12-05 (Part 25 restart)
- Errors were cell-order issues: m_ref deleted by design after saving ref logits; my old cleanup list also deleted `ref`.
- Replaced with 3 self-contained cells (setup / functions / test) that also work after a runtime restart. Rerun Cell 1 before rerunning Cell 3.

### 2026-12-05 (Part 25 done, Kaggle)
- ref ppl 7.1589 (2 chunks). Folded own forward: max 2.72e-4, mean 9.8e-6. 49 random frames + skip matrices: max 2.85e-3, mean 2.3e-5, argmax 1.0000, ppl 7.1589 = ref.
- Frame layout verified: 49 frames (embedding out, after each attention, after each MLP); layer reads W@Q_a, writes Q_b^T@W, skip S=Q_a^T Q_b.
- Next: Part 26 = PCA frames computed sequentially + slicing to k columns + RMSNorm dividing by original width. Compare math vs generic calibration.

### 2026-12-05 (Part 26 prep)
- Sequential slicing algorithm verified in numpy toy: k=D diff 8e-14, shapes correct.
- Implementation choices: PCA on RMS-normalized signal (paper Eq. 8, flag normalize); RMSNorm divides by original width D (from memory of official code, unverified); all 49 frames incl. embedding and last block sliced; first token included.
- Param arithmetic (unverified until printed): tied original 494M; sliced k=640 ~470M (embedding+head can't be tied after slicing) -> only ~5% smaller than original, ~25% smaller than untied dense.
- Reference (Part 22 simulation, k=640): math 5.39, generic 5.59, dense 4.72.


### 2026-12-05 (Part 26, first real slicing, k=640, Qwen2.5-0.5B)
- Math ppl (414 test chunks): math basis (128 calib chunks) 5.971; generic basis (384 chunks) 5.596. Simulation said 5.39 / 5.59, dense ~4.72. Real slicing REVERSED the ordering; generic matches simulation, math basis moved +0.6.
- Variance kept: math mean 0.994 min 0.986; generic mean 0.993 min 0.961. Params: sliced 470M vs 494M tied original (-5%), vs 630M untied (-25%).
- Confound: calibration size differs (128 vs 384 chunks). Next: 2x2 control (math 384, generic 128). Cell 5 sanity (k=896 ppl 7.1589; dense ppl ~4.72) output not yet seen.
- Confidence that advantage survives real slicing: lowered from ~60% to ~40% (subjective).

### 2026-12-05 (Part 26 sanity checks passed)
- k=896 with PCA frames: ppl 7.1589 = ref, argmax 1.0000, max diff 3.9e-3, mean 3.3e-5. Slicing pipeline reproduces dense model at full width.
- Dense own-forward (fp32), 414 math test chunks: ppl 4.713 (use this as the baseline from now on).
- k=640 vs dense: math calib (128) +26.7%, generic calib (384) +18.7%.
- Next: Cell 7 size control (math 384, generic 128).


### 2026-12-05 (decision: second model)
- Picking TinyLlama/TinyLlama_v1.1 (Apache-2.0, Llama-2 architecture, SlimPajama; has a Math&Code sibling). GSM8K accuracy unusable -> perplexity only. Kaggle "T4 x2" = two 15GB GPUs; keep code under ~12GB.
- Pre-registered: equal calibration sizes, both simulation and real slicing, k ~ 87.5/75/62.5% of width, paired loss gaps with 95% CI; success = math basis beats equal-size generic with gap > CI at >=2 sizes in real slicing; report everything, keep Qwen results.
- Waiting for user's own explanation of why simulation did not carry over to real slicing.


### 2026-12-05 (user's hypothesis)
- Hypothesis: math-calibrated slice loses general language (can't read the question), generic slice keeps a thin version of everything; a bigger model keeps enough language after slicing.
- Existing evidence: simulation k=768 wiki ppl math basis 33.5 vs generic 21.4 (dense 16.84). Not yet measured in real slicing.
- Rival explanation: calibration noise (math basis improved 5.971 -> 5.649 going 128 -> 384 chunks).
- Test: Cell 9 splits GSM8K test loss into question vs answer tokens + wikitext ppl, math384 vs generic384, k=640, Qwen-0.5B.
- Size test plan: Qwen2.5-1.5B vs 0.5B (one variable), scale calibration chunks with width. TinyLlama separately tests the "math-heavy training" confound.

### 2026-12-05 (calibration mix sweep, Qwen-0.5B, k=640, 384 chunks)
- Question ppl / answer ppl / wiki ppl by math fraction: 1.0: 16.05/2.784/188.9 | 0.67: 14.86/2.860/58.9 | 0.33: 13.40/3.068/46.7 | 0.10: 14.00/3.934/42.1 | 0.0: 22.22/12.36/39.7 (dense 12.41/2.445/17.07).
- Overall math-text ppl (my arithmetic): 5.65, 5.57, 5.57, 6.57, 15.7. Best mixes 0.33-0.67; gain over pure math ~1.4%.
- 0.0 mix reads questions worst: domain language (numbers, units) is needed, not just general language. One-chunk composition change moved question ppl ~0.9% (rough calibration noise).
- Caveats: exploratory (mix chosen on test), CIs cover eval sampling only, template confound, perplexity only.
- User's size hypothesis, precise form: pure-math question-reading penalty vs 0.33 mix (+0.18 nats at 0.5B) shrinks at larger width. Test: Qwen2.5-1.5B, k ~ 71% of width, calibration scaled with width (~650 chunks/mix).
- Need GPU memory info to write a lean loader for 1.5B.

### 2026-12-05 (Qwen2.5-1.5B plan)
- Kaggle GPUs: 2 x Tesla T4, 14.6 GiB each (not one 30 GB). Design: dense weights + sliced result on CPU, one layer on GPU at a time; evaluation moves one model to GPU at a time.
- Model: Qwen2.5-1.5B (config from memory: width 1536, 28 layers, 12 heads, 2 kv heads; verify in Cell 3 output).
- Pre-registered size test: question-token gap (pure-math minus 0.33 mix) at k=1096 (71% of width), 640 calibration chunks. 0.5B reference +0.180 +/- 0.020. Supported if 1.5B interval entirely < 0.16; no change if it overlaps 0.16-0.20; against if above. Also report answer-token advantage (0.5B: -0.097).
- Next: run Cells 1-3 (new session), paste config line + two report lines; then main experiment.


### 2026-12-05 (Qwen2.5-1.5B setup checks passed)
- Config: width 1536, 28 layers, 12 heads, 2 kv heads, hd 128, theta 1e6, tied. Dense untied 1777M params (tied ~1544M).
- Dense own forward vs HF: ppl 5.8263 = ref, argmax 1.0000, max diff 4.16e-4. Full-width slicing: ppl 5.8263, argmax 1.0000, max diff 3.32e-3. GPU back to 0.01 GiB.
- Next: main size experiment (k=1096, 640 chunks, math fraction 1.0 vs 0.33) with preregistered rule.

### 2026-12-05 (Qwen2.5-1.5B size test, k=1096 of 1536, 640 chunks, preregistered)
- Dense: Q 11.301 | A 2.233 | wiki 12.03. Pure math: 13.192 / 2.391 / 106.11. 0.33 mix: 12.647 / 2.496 / 28.56.
- Question gap +0.0422 +/- 0.0165 (0.5B: +0.1803). Answer gap -0.0430 +/- 0.0042 (0.5B: -0.0969). VERDICT: supported (interval < 0.16).
- Both effects shrank: reading penalty -77%, answer advantage -56%; mix improved more on answers (+25.5% -> +11.8% vs dense). Methods converge with size.
- Net (my arithmetic, no CI yet): 0.5B math slice +1.5% ppl worse, 1.5B -0.9% better (4.77 vs 4.81; dense 4.30).
- Params: sliced 1335M vs dense untied 1777M (-24.9%), tied original 1544M (-13.5%). Runtime: dense eval 304s, slice 692s, eval 270s per slice.
- Caveats: one model pair (depth/heads/training differ), one k fraction, perplexity only.
- Saved: /kaggle/working/exp_qwen15b_k1096.pt (download it).


### 2026-12-05 (net gap at 1.5B)
- NET gap (pure math - 0.33 mix), all GSM8K text, k=1096: -0.0086 +/- 0.0074 nats/token (-0.85% ppl); interval -0.016..-0.001 excludes 0 barely, but covers eval sampling only. 0.5B net was ~+1.5% (worse).
- Calibration noise (one-chunk composition change moved 0.5B question ppl ~0.9%) is comparable to the effect -> not yet distinguishable.
- Reframed finding: domain calibration reallocates capacity (answers up, reading/general down); net ~0 at k=71%.
- Preregistered replication: 3 draws (draw 0 = existing), 640 chunks each, math fractions 1.0 and 0.33. Net edge supported only if negative in all 3 draws; mixed signs = no detectable net effect.
- Next: accuracy via KV-cache generation on own weights (dense check vs HF first).


### 2026-12-05 (0.5B replication, 3 draws, K=640, 384 chunks; draw 0 reproduces earlier +0.1803/-0.0969)
- Question gap: +0.1803, +0.1366, +0.2135 (mean +0.177, sd 0.039). Answer gap: -0.0969, -0.1175, -0.1249 (mean -0.113, sd 0.015). Net: +0.0150, -0.0149, +0.0118 (mean +0.004, sd 0.016).
- 1.5B (my arithmetic): question mean +0.033 (sd 0.051), answer mean -0.046 (sd 0.005), net mean -0.014 (sd 0.024).
- Pattern: answer advantage at both sizes (6/6 draws); reading penalty clear at 0.5B (3/3 positive), small/variable at 1.5B; every 0.5B question-gap draw > every 1.5B draw; net ~0 at both (mixed signs). Both effects shrink with size (question -81%, answer -59% by means).
- Limits: 2 sizes of one family (depth/heads/training differ), k fraction 71% only, perplexity only, template confound, draw-to-draw sd 2-6x the eval-only intervals.
- Confidence: reading penalty shrinks with scale in Qwen2.5 ~85%; across families ~40%; net perplexity edge ~25%.
- Prediction fixed before accuracy: 0.5B pure-math slice should NOT beat 0.33-mix on GSM8K accuracy; 1.5B pure-math slice should be >= mix.
- Next: generation code (KV cache) checked against HF on dense model; then accuracy for both slices, >= 2 draws.


### 2026-12-06 (accuracy notebook)
- Built sliced_gsm8k_accuracy.ipynb: own KV-cache generation (shared 4-shot prefix, left-padded questions), run_accuracy with resume, summary with McNemar per draw. Numpy mirror of cache logic matched no-cache reference 5/5; PyTorch run untested until Cell 4.
- Protocol: first N_Q=660 GSM8K test questions, 4-shot (train 0-3), greedy, max 400 new tokens, stop at first complete "answer is <num>" line (same pattern as scorer). Draws [0,1]; math fractions 1.0 vs 0.33; K=640/TOTAL=384 (0.5B), K=1096/TOTAL=640 (1.5B).
- Preregistered: 0.5B pure-math must not beat mix (mean diff <= 0); 1.5B pure-math >= mix (mean diff >= 0); |diff| < ~2 pts = no detectable difference.
- First accuracy numbers from REAL slicing (earlier 22.8 vs 15.9 were simulation).


### 2026-12-06 (accuracy vs width, Qwen2.5-0.5B, real slicing, draw 0, n=660)
- k=512 (373M params): math 11.2% (74), mix 4.7% (31), no-marker 40/43. k=384 (277M): math 5.5% (36), mix 1.5% (10), no-marker 35/187 (mix breaks answer format). Dense 36.8% (243), 494M tied.
- Retention vs dense (math/mix): 640: 52/29%, 512: 30/13%, 384: 15/4%. Ratio math/mix: 1.8x, 2.4x, 3.6x. Diff in points: +8.5, +6.5, +3.9.
- Kept normalized variance still 0.989 at k=384 yet accuracy collapses: variance is a poor proxy for function.
- Prediction (math <10% at k=384, ~70%) held. Strong claim (child beats native smaller models) not supported; no native comparator below 494M in Qwen family.
- Earlier-session result files were lost (Kaggle). Always download /kaggle/working or Save Version.
- Next: 1.5B accuracy, DRAWS=[0], MODEL=Qwen2.5-1.5B (preregistered: pure-math >= mix).


### 2026-12-06 (Qwen2.5-1.5B real-slicing accuracy, n=660, draw 0)
- NOTE: summary-table row labelled 640 was k=1096 (71% of width) because 0.5B file names were reused.
- Dense 68.5% (452/660, no-marker 76). k=1096 (1335M params): math 49.2% (325), mix 31.2% (206), diff +18.0 (only-math 152 / only-mix 33, p<0.001; eval-only 95% ~ +/-3.8). Retention 72% vs 46%. (0.5B at 71%: 52% vs 29%, diff +8.5/+6.7.)
- Width sweep 1.5B (draw 0): k=512 (33% width, 607M): math 7.6% (50), mix 1.5% (10). k=384 (25%, 453M): math 2.4% (16), mix 1.2% (8), mix no-marker 567/660.
- Preregistered: 0.5B prediction failed; 1.5B prediction (math >= mix) held. Size hypothesis supported at 71% width (one draw at 1.5B; depth/training also differ).
- Strong claim not supported: native 0.5B (494M) 36.8% vs sliced 1.5B child 607M 7.6%; at 1335M child 49.2% vs ~62% rough line between native 0.5B and 1.5B.
- Confidence: math>generic accuracy at 71% width ~95%; retention improves with scale ~75%; child beats native ~5%.
- TODO: check dense no-marker extraction; download acc_*.json (Kaggle loses them); consider second 1.5B draw, out-of-distribution math set, other model family.

### 2026-12-06 (scorer check, dense 1.5B no-marker outputs)
- 76/660 dense outputs lack "answer is"; fallback (last number) scored 43 correct. Sampled 6: 5 correct, 1 reasoning error. Trailing junk ("You are an AI assistant...") had no digits in the sample, but may in other cases.
- Worst-case bound: if all 33 wrong no-marker were actually correct, dense 73.5%, retention math 67% / mix 42% (vs 72/46); math-vs-mix gap moves <= ~1.8 pts.
- Fix: extract_pred2 truncates at "Question:", "\nYou are", "You are an AI" before fallback; applied uniformly offline to all saved outputs; report old and new numbers. Post-hoc change, disclosed.

### 2026-12-06 (rescore result + OOD plan)
- Rescore with extract_pred2 (truncate at junk markers): 0 changes across 7 saved files + pilot (4,684 outputs). Scorer unchanged; numbers stand (k=1096: 49.2 vs 31.2, only-math 152 / only-mix 33, p=1.9e-19; dense 68.5%; retention 72%/46%).
- OOD plan (1.5B, k=1096, draw 0, re-sliced): (a) SVAMP test (ChilleD/SVAMP, MIT; community note on some wrong answers), same template; (b) first 330 GSM8K test questions with Problem:/Solution: wrapper (ending "So the answer is" kept).
- Preregistered: advantage persists if math-mix >= +5 pts on SVAMP and >= +9 pts on alt wrapper, each with McNemar p<0.01; <+5 on alt = largely template-bound.
- Second GSM8K calibration draw at 1.5B postponed behind OOD tests.


### 2026-12-06 (OOD tests, Qwen2.5-1.5B, k=1096, draw 0, re-sliced)
- SVAMP test (n=300, same template): dense 75.0% (225, no-marker 37), math 52.7% (158), mix 38.7% (116); diff +14.0; only-math 54 / only-mix 12; p=1.7e-7; my 95% interval ~[8.9,19.1]. Retention math 70% / mix 52%.
- GSM8K first 330 with Problem:/Solution: wrapper: dense 60.9% (201), math 48.5% (160), mix 28.5% (94); diff +20.0; 78/12; p=5.2e-13; interval ~[14.8,25.2]. Retention 80% / 47%.
- Both preregistered thresholds met (>= +5 SVAMP, >= +9 alt). Advantage not GSM8K-template-only (within limits: same ending phrase and 4 shots; calibration still GSM8K).
- Flags: re-slice recheck vs saved GSM8K answers did not run (files absent); dense SVAMP has 37 no-marker outputs (retention approximate); one draw.
- Confidence: math>mix at 71% width ~95%; not template-only ~85%; replicates across draws at 1.5B ~80%; child beats native small ~5%.
- Not measured: accuracy with no-math (WikiText-only, SliceGPT-style) calibration.


### 2026-12-06 (math-fraction sweep, Qwen2.5-0.5B, k=640, draw 0, n=660, 384 calib chunks)
- Accuracy by math fraction (math chunks): 1.0 (384) 19.1% (126) | 0.67 (257) 17.6% (116, vs pure 45/55 p=0.37) | 0.33 (127) 10.6% (70, 25/81 p=4.5e-8) | 0.10 (38) 5.0% (33) | 0.0 (0) 2.6% (17); no-marker 16/21/15/7/512. 1.0 and 0.33 reproduced earlier counts exactly (126, 70).
- Preregistered: monotone rise held; 0.67 > pure+3 failed; 0.0 < 3% held (format breakdown at 0.0: 512/660 no answer line).
- Same slices' perplexity (earlier sweep): wiki ppl 188.9 / 58.9 / 46.7 / 42.1 / 39.7 (dense 17.07); answer ppl 2.784 / 2.860 / 3.068 / 3.934 / 12.363. 0.67 keeps ~92% of pure-math accuracy with ~3x less Wikipedia damage.
- Confound: lowering math fraction also lowered math-data amount (384/257/127/38/0 chunks). Next: fixed 384 math chunks + added general text (192/384/768). Predictions: g192 within 3 pts of pure (70%); g768 beats old 0.33 mix by >3 (75%); g768 within 3 of pure (35%).


### 2026-12-06 (fixed-math-data sweep, 0.5B, k=640, draw 0, n=660; uploaded files verified)
- 384 math + {0,192,384,768} general: 19.1% (126), 17.0% (112), 16.1% (106), 11.1% (73); no-marker 16/21/22/19. Earlier 0.67 mix (257 math) 17.6%; 0.33 mix (127 math) 10.6%.
- Same share, different math amount: 67%: 17.0 vs 17.6; 33%: 11.1 vs 10.6 -> share, not math amount, drives accuracy in this range. Hypothesis (untested): PCA allocates directions by variance, so token share sets weight of math directions.
- Preregistered: g192 within 3 pts held; g768 > old 0.33 by 3 failed; g768 within 3 of pure no. (1/3.) Final table cell output not seen (m384 files not uploaded); comparisons unpaired (+/- ~4 pts).
- From uploaded files: 1.5B k=1096 overlap: math&mix 173, only-math 152, only-mix 33; of 452 dense-solved: math 285 (63%), mix 181 (40%); slice solves dense-missed: math 40, mix 25. 1.5B k=512 math vs mix p=9e-8; k=384 p=0.15 (n.s.). 0.5B fraction sweep: all neighbouring pairs significant except 1.0 vs 0.67 (p=0.37).
- Lost files: 0.5B draw 1 and 0.5B K512/K384 raw outputs (numbers only in logs).


### 2026-12-06 (second calibration draw, Qwen2.5-1.5B, k=1096, n=660)
- Dense 68.5% (452). Draw 0 reproduced exactly: math 49.2% (325), mix 31.2% (206). Draw 1: math 44.8% (296), mix 29.7% (196). Diff +18.0 / +15.2 (mean +16.6). Retention math 72% / 65%, mix 46% / 43%. Total run 8298 s.
- Draw 1 paired counts unavailable (files not uploaded); unpaired interval ~ +/-5 pts excludes 0. Math slice varies 4.4 pts between draws, mix 1.5.
- Size effect holds in both draws: 1.5B retention > 0.5B retention for both slice types (0.5B math 52/52, mix 29/34; 1.5B math 72/65, mix 46/43). Caveat: depth/heads/training differ.
- Exact reproduction of draw 0 supports that the earlier OOD slices (draw 0, integrity check skipped) were the same slices.
- Confidence: math>mix across draws ~97%; not template-only ~90%; retention improves with scale ~85%; child beats native small ~5%.
- Download the new acc_*.json files (session files vanish).


### 2026-12-07 (multistage notebook)
- Searched prior work: FLAP, SlimGPT, SlimLLM, NIRVANA (training-free structured pruning with calibration + compensation); 'Think Before You Prune' reports task-specific GSM8K calibration beats generic at low sparsity; SliceGPT appendix already varies width per layer. Novelty NOT established; frame as combination/ablation at equal budgets.
- Built multistage_compression.ipynb: slice + MLP channel pruning with ridge least-squares refit + task vocabulary (byte fallback) + optional spectrum widths; resumable; fine-tuning excluded (saved weights for later).
- Numpy-verified: exact at nothing-removed (3e-13); refit error 0.64 vs 0.84 (75%), 1.26 vs 1.65 (50%); byte fallback lossless. Param formula matches all 6 measured sizes. PyTorch untested until Cell 4 checks.
- Predictions: S+V beats S by >10 pts at equal size (85%); refit beats plain prune held-out (85%); vocab-only within a few pts of dense (75%); S+M+V best (55%).


### 2026-12-07 (multistage notebook, Qwen2.5-0.5B, 300M budget, pure-math calibration, n=660)
- Checks: gen identical to HF 6/6 (dense, full-width compress); dense+task vocab 4/6 (below 5/6 bar; OOV 5/1279); held-out loss dense 0.662 | MLP50% refit 1.447 | no refit 2.134.
- Task vocabulary 14087 tokens (9.3%). Dense 494M 36.8% (243). S_300M (k=408, 295M) 4.5% (30). S+V_300M (k=648, 297M) 19.1% (126). S+M+V_300M (k=712, mlp_keep 0.885, 300M) 23.9% (158). S+M infeasible.
- Vocabulary drives most gain (+14.6 pts); MLP step +4.8 pts unpaired (+/-4.4), confounded with width change. S is a weak baseline; use S+V as slice-only baseline.
- Above earlier slice-only frontier (470M 19.1, 373M 11.2, 277M 5.5). ~65% of dense accuracy at 61% params: no native comparison yet.
- Flag: S+V count 126 equals earlier k=640 slice-only count; verify per-question once files uploaded.
- Next: V_only accuracy; allocation sweep k in {0.6,0.7,0.9,1.0}D at 300M. Predictions: V_only >= 33.8% (65%); best allocation intermediate (65%).


### 2026-12-07 (paired tests + frontier, Qwen2.5-0.5B, pure-math calibration, n=660)
- Paired: S+V - S +14.5 (+/-2.8, p=2.6e-24); S+M+V(k712) - S+V +4.8 (+/-3.1, p=0.003; confounded with width change); V_only - S+M+V(k712) +10.2 (+/-3.7, p=1.1e-7). S+V vs earlier k=640 slice-only: 126 each but only 33/33 unshared -> coincidence.
- V_only 34.1% (225) at 383M (78% params, 93% of dense acc; vs dense 36.8% unpaired, interval ~+/-5). Allocation at 300M: k=712 (mlp .885) 23.9%, k=800 (.74) 28.2% (186), k=896 (.612) 26.2% (173); k=536/624 infeasible. k=896 wastes ~38.5M on skip matrices.
- Predictions: V_only >= 33.8% held (34.1%); best allocation intermediate held (k=800, unpaired).
- Missing baseline: M+V with no rotation (mlp_keep ~0.735 at 300M). Prediction: >= 28.2% (65%).
- Not established: slicing helps; beats native small model; 1.5B behaviour. Prior work (FLAP/SlimGPT/etc.) already covers pieces; frame as equal-budget ablation.


### 2026-12-07 (no-rotation baseline, Qwen2.5-0.5B, 300M budget, pure-math calibration, n=660)
- M+V_norot (mlp_keep 0.735, task vocab, no rotation/skips): 30.3% (200), no-marker 51. Prediction (>=28.2%) held.
- Paired vs norot: k800 -2.1 (+/-3.2, p=0.24); k896 -4.1 (+/-3.1, p=0.014); k712 -6.4 (p=0.0008); S+V -11.2; S -25.8. V_only (383M) +3.8 above norot (p=0.026), +5.9 above k800 (p=0.002).
- Conclusion (single draw): residual slicing gives no detectable benefit at 300M; value comes from task vocabulary and MLP pruning with LS refit. Caveat: equal params, not equal compute/latency.
- Implication: paper draft needs an equal-budget ablation section; no method novelty claim (known components). 
- Next: norot with frac=0.33 calibration; draw-1 replicates for norot and k800. Predictions: generic-calibration norot >3 pts lower (65%); draw-1 norot within 3 pts of 30.3 (70%).


### 2026-12-07 (replicates, Qwen2.5-0.5B, 300M budget, n=660)
- norot (M+V, no rotation) draw 0 30.3% (200), draw 1 32.0% (211): diff -1.7 (p=0.3). k800 draw 0 28.2% (186), draw 1 24.4% (161): diff -3.8 (p=0.014). Draw 1: norot - k800 = +7.6 (+/-3.4, p=2.5e-5); draw 0 +2.1 (p=0.24); pooled +4.8 (+/-2.6, question sampling only). Means 31.1% vs 26.3%.
- norot with 0.33-math calibration: 27.3% (180) vs 30.3%: -3.0 (+/-3.3, p=0.085): inconclusive. Task calibration matters less for the MLP step than for slicing (hypothesis: slicing damage makes calibration critical; untested).
- Predictions: draw-1 within 3 pts held (+1.7); generic-calibration >3 lower: borderline/inconclusive.
- Built multistage_compression_v2.ipynb (norot recipe built in; default 1.5B, budgets 1000M/700M, DRAWS [0], SLICE_CHECK on). 1.5B plan: norot mlp_keep 0.694/0.435; sliced k=1376 mlp_keep 0.692/0.403; V_only ~1354M untied.
- Predictions (1.5B): norot(1000M) >= V_only-3 pts (60%); norot beats slice at 700M (65%); V_only within 5 pts of dense (75%).


### 2026-12-08 (Qwen2.5-1.5B, pure-math calibration, draw 0, task vocab, n=660)
- Dense 68.5% (452). V_only 1354M 66.2% (437): -2.3 (+/-2.2, p=0.053). M+V norot 1000M 57.3% (378); S+M+V k=1376 1000M 57.0% (376): +0.3 (p=0.93). M+V norot 700M 48.8% (322); S+M+V 700M 42.9% (283): +5.9 (+/-3.5, p=0.0015). V_only vs earlier slice-only k=1096 (1335M, 49.2%): +17.0 (p=2e-15). M+V 1000M vs 700M: +8.5.
- Predictions: V_only within 5 of dense held; norot beats slice at 700M held; norot(1000M) within 3 of V_only failed (-8.9; V_only 35% bigger, badly specified).
- Conclusion: at equal params, no benefit from residual slicing at 0.5B (2 draws) or 1.5B (1 draw); vocabulary restriction + MLP pruning is the efficient path. Single draw at 1.5B.
- Next: equal-size test vs native 0.5B (494M tied, 36.8%): derive from 1.5B at 516M untied (494M tied-eq, mlp_keep 0.276) and 630M (0.374). Predictions: 516M beats 36.8% (60%); 630M beats by >=5 pts (75%). Tied-equivalence assumes un-folding final norm scale; not verified.


### 2026-12-08 (equal-size test vs native 0.5B, 1.5B-derived, norot, pure-math calibration, draw 0, n=660)
- M+V 630M (mlp_keep 0.374): 43.8% (289), no-marker 25. M+V 516M (0.276): 31.5% (208), no-marker 39. Native 0.5B 494M tied: 36.8% (243).
- vs native (unpaired): 630M +7.0 (+/-5.3); 516M (494M tied-equivalent) -5.3 (+/-5.1, borderline). Within derived: 630M vs 700M -5.0 (p=0.005); 630M vs 516M +12.3 (+/-3.6, p=3e-11).
- Predictions: 516M beats native FAILED; 630M beats by >=5 HELD. Log-linear extrapolation over-optimistic (46/41.5 predicted; 43.8/31.5 actual).
- Rough break-even ~570M (~10% above native size). Best frontier: 0.5B-derived up to ~500M (V_only 383M 34.1%; norot 300M 30.3/32.0), 1.5B-derived above ~570M. 1.5B cannot reach 300M with no rotation (needs >=313M at mlp_keep 0.1).
- Not supported: extracted model beats native at equal size (single draw). Next: second draw for 630M/516M; then fine-tuning batch with identical recipe for derived 516M and native 0.5B (LoRA), preregistered.
- Tied-equivalence assumes un-folding the final norm scale is exact; not verified.


### 2026-12-08 (replicate + fine-tuning notebook)
- Replicate draw (1.5B-derived, norot, n=660): 630M 43.8 / 43.2 (p=0.78 between draws); 516M 31.5 / 29.5 (p=0.24). Mean vs native 0.5B (36.8): 630M +6.7 (+/-5.3), 516M -6.3 (+/-5.1). Equal-size loss at 494M tied-eq now outside noise (unpaired).
- Built finetune_comparison.ipynb: LoRA r=32 on q,k,v,o,gate,up,down; 2 epochs GSM8K train, answer-token loss + EOS, batch 16, LR 2e-4 cosine; identical recipe for native 0.5B (494M tied), 0.5B task-vocab (383M), and 1.5B-derived 516/630/700/1000M. Eval unchanged (first 660 test, 4-shot, same scorer). Resumable; smoke tests A-D before long run.
- Preregistered rule: derived beats FT native if >= +3 pts with p<0.01; tie within 3; loss if <= -3 with p<0.01. Predictions: all models improve (95%); derived gain more (70%); 516M within +/-3 of FT native (45%); 630M beats FT native by >=3 (55%).
- Untested: training code (no PyTorch here); fp16 stability; speed. One seed/draw per model.


### 2026-12-09 (LoRA fine-tuning, identical recipe; n=660; one seed)
- After FT (before->after): native_0.5B 494M 36.8->36.7 (242); V_only_0.5B 371M tied-eq 34.1->32.3 (213); M+V_516M 495M 31.5->40.6 (268); M+V_630M 608M 43.8->48.8 (322); M+V_700M 679M 48.8->50.8 (335); M+V_1000M 978M 57.3->55.0 (363). Val loss fell ~0.2-0.3 nats for all.
- Paired vs FT native: V_only -4.4 (p=0.013); 516M +3.9 (+/-4.0, p=0.065); 630M +12.1 (p=2e-8); 700M +14.1 (p=3e-10); 1000M +18.3 (p=2e-18). Paired FT effect: 516M +9.1 (p=4e-6), 630M +5.0 (p=0.015), 700M +2.0 ns, 1000M -2.3 ns, V_only -1.8 ns.
- Rule: 516M inconclusive (leans win); 630/700/1000 win. Predictions: all improve FAILED; derived gain more held for 516/630; 516M within +/-3 not met numerically; 630M >=+3 held.
- Interpretation (hypothesis): FT repairs compression damage, adds little to intact models; no-answer-line counts fell sharply (native 23->7, 1000M 31->3). Loss is a poor proxy for accuracy (3rd time).
- Open: seed noise; native's FT change unpaired; tied-equivalence unverified. Next: seed-1 repeat of native_0.5B and M+V_516M (SEED=1, TAG="_seed1", BUDGETS=[516e6]); then distillation from the 1.5B parent for both.


### 2026-12-09 (seed 1 native + distillation notebook)
- Native 0.5B label fine-tuning seed 1: 33.2% (219) vs seed 0 36.7% (242): +3.5 (+/-3.3, p=0.049) between seeds -> seed noise ~3.5 pts. Native FT mean 34.9 vs pre-FT 36.8. Derived 516M (seed 0, 40.6) minus native 2-seed mean: +5.7 (+/-3.6). Derived seed 1 not run.
- Built distillation_comparison.ipynb: dense 1.5B teacher caches top-64 next-token probs on GSM8K train solutions once; students (derived 516M/630M from the 1.5B, native 0.5B) trained with identical LoRA recipe, KD_ALPHA=1, evaluation unchanged. One session: 1.5B first, then 0.5B. Untested (no PyTorch here); smoke tests E,F,A,G,D.
- Preregistered: primary derived 516M vs native, both distilled, 2 seeds: WIN if mean >= +3 and both seeds positive; LOSS if <= -3 and both negative; else TIE. Predictions: distilled native > label-FT mean 34.9 (55%); distilled derived 516M >= 40.6 (55%); primary WIN (50%).
- Caveats: KD on human text only; top-K sparse targets; untuned recipe; tied-equivalence unverified.


### 2026-12-09 (distillation from dense 1.5B teacher; top-64, KD_ALPHA=1, LoRA, n=660)
- Distilled (seed0/seed1): native_0.5B 41.4 (273) / 41.5 (274); derived 516M 44.8 (296) / 44.1 (291); derived 630M 53.3 (352) seed0 only. Label FT: native 36.7/33.2, 516M 40.6, 630M 48.8. Before: 36.8, 31.5, 43.8.
- Primary derived516 - native: seed0 +3.5 (+/-4.0, p=0.10); seed1 +2.6 (+/-3.8, p=0.22); mean +3.05; pooled +3.03 (+/-3.2). Rule WIN by the letter (margin 0.05); not significant. 630M vs native +12.0 (p=1.2e-8, one seed).
- KD vs label FT (paired): native s0 +4.7 (p=0.013), s1 +8.3 (p=2e-5); 516M +4.2 (p=0.03); 630M +4.5 (p=0.02). KD vs before: 516M +13.3, 630M +9.5. Seed-to-seed: native -0.2, 516M +0.8 (label FT swing was 3.5).
- Predictions all held (primary marginally). Derived edge not larger under KD (+3.0 vs +3.9..+5.7 label FT). Derived starts 5.3 below native before training -> hunch 'less training time' NOT supported (not directly measured).
- No-answer-line counts higher under KD (native 18-19, derived 32-33 vs 7, 10 under label FT): possible format loss; KD_ALPHA=0.5 untested.
- Next: update paper to v0.2; optional: mixed loss for primary pair; learning-curve test.
