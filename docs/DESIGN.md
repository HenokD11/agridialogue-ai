# Design principles

1. **One way in.** The bot calls `AdvisoryModule.handle()` and nothing else. Safety runs there first, so no path can skip it.
2. **Rules first, models second.** Fixed safety rules always run. The safety model may only add caution, never remove it.
3. **Fail towards an expert.** A model or service that is down, slow or unclear means escalate, never guess.
4. **Simple models win ties.** Keep the current method unless a new one is clearly better on held-out scenarios. Fine-tuned E5 and AfroXLMR did not beat logistic regression on E5, so they were left out.
5. **Test on whole scenarios.** Split by scenario, never by row, and choose settings inside the training folds. Report an interval and a simple baseline.
6. **Bench once.** Score committed code one time per version. Never tune on it.
7. **Plain replies.** Short sentences, one idea, no technical words. Every reply that asks, refuses or warns has fixed wording.
8. **Few parts.** The base install needs only numpy, scikit-learn and scipy. Tests and the demo run without models or data.
9. **Keep it repeatable.** Pin model versions, fix seeds, and write every reported number to a file in `docs/`.

Version 0.1.0 files (`assistant.py`, `router.py`, `planner.py`, `search.py`, `policy.py`, `evaluate.py`) are kept for comparison. Do not improve them.
