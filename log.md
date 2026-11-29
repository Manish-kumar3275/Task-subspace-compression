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
