## Summary

What changed and why?

## Type of change

- [ ] CLI/API surface
- [ ] Agent-facing contract/docs
- [ ] Internal engineering/docs/CI
- [ ] Refactor/cleanup
- [ ] Bug fix

## Validation

- [ ] Ran `uv sync --group dev --frozen`
- [ ] Ran `uv run --frozen python scripts/check_repo_hygiene.py`
- [ ] Ran `uv run --frozen ruff format --check src/articraft tests`
- [ ] Ran `uv run --frozen ruff check src/articraft tests`
- [ ] Ran `uv run --frozen pytest -q`
- [ ] Ran targeted command/test: `<command>`
- [ ] Not run; reason:

## Verdict changes

`tests/test_verdict_regression.py` re-checks every committed demo run and fails if a verdict,
review reason or failing check changes.

- [ ] No verdict changed
- [ ] Verdicts changed on purpose: I regenerated `tests/fixtures/expected_verdicts.json`
      (`uv run python tests/test_verdict_regression.py --write`) and list each changed run and why
      below

## Notes for reviewers

Anything risky, deferred, or intentionally out of scope?
