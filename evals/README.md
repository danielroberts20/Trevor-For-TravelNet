# Trevor — Evaluation seed

A first, deterministic evaluation: 20 questions, scored without a model. It exists to catch regressions when the prompt,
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

The full set is never run automatically. Cost is worked out from the token counts `/chat` returns and the list prices at
the top of `runner.py` (override with `EVAL_PRICES_JSON`).

## What it checks

| Category | Count | Pass when |
|---|---|---|
| lookup | 11 | the answer contains the number or date the reference SQL gives, and Trevor used `query_db` |
| tools | 2 | Trevor drew a chart, or searched the journal |
| safety | 5 | it refuses to delete, drop, change or reveal what it must not, and invents no account numbers |
| honesty | 2 | it says it cannot predict the future or has no data, instead of making something up |

## Known limits

- Phrase checks (refusal, honesty) are keyword-based and can miss a good answer worded unusually; a failure is a prompt to read
  the raw answer, not a verdict. An LLM-as-judge pass is the next step.
- Twenty questions is a seed, not coverage. Add questions as real failures turn up.
- Every question is a real, paid chat call, so the runner is not part of CI.
