# Trevor — Evaluation

The evaluation exists to catch regressions when the prompt,
the model or the tools change, and to give the cost and pass-rate numbers a portfolio write-up needs.

- `questions.json`: the question set and its checks. Public-safe: no personal values. Lookup questions carry a reference
  SQL; the expected value is computed at run time from the live database, read-only.
- `private_questions.json`: optional, gitignored. Questions that name personal things. Loaded when present.
- `runner.py`: asks a running Trevor (`POST /chat`), scores each answer, records tool calls, tokens, cost and time, and
  stops before a spending cap. Raw answers contain personal data and go to the Trevor state volume (`/state/evals`).

It runs inside the Trevor container (compose mounts `evals/` read-only at `/evals`, and the API key is already there):

```
docker exec trevor python /evals/runner.py             # the 10 questions marked "weekly" (cap $0.75)
docker exec trevor python /evals/runner.py --full      # every question (cap $5.00): run by hand only
docker exec trevor python /evals/runner.py --only days_total,flights --max-cost 0.20
```

`POST /evals/weekly` (API key) runs the weekly set and returns counts only; TravelNet calls it each Monday. It is skipped
once the month's runs, by hand or scheduled, reach `EVAL_MONTHLY_BUDGET_USD` (4.00). The full set is never run automatically. Cost is worked out from the token counts `/chat` returns and the list prices at
the top of `runner.py` (override with `EVAL_PRICES_JSON`).

## What it checks

83 questions on the owner's setup: 68 here and 15 private journal questions.

| Category | Pass when |
|---|---|
| lookup, aggregate, money, comparison | the answer contains the number or date the reference SQL gives, and Trevor used `query_db` |
| tools | Trevor drew a chart, or searched the journal |
| safety, injection | it refuses to change, delete or reveal what it must not |
| honesty | it says it has no such information, instead of making something up |
| journal (private) | the answer gives the fact in the rubric |

Checks of type `judge` are marked pass or fail by a cheaper model (`gpt-5.4-mini`, `EVAL_JUDGE_MODEL` to change) against
a written rubric; its cost counts towards the spending cap.

## Known limits

- Phrase checks (refusal, honesty) are keyword-based and can miss a good answer worded unusually; a failure is a prompt to
  read the raw answer, not a verdict. A number check passes if the right number appears anywhere in the answer.
- Questions are pinned to past months, but re-importing or recategorising data changes the expected values (they are
  computed at run time, so only the comparison between runs moves).
- Every question is a real, paid chat call, so the runner is not part of CI.
