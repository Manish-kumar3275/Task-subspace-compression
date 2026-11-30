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
