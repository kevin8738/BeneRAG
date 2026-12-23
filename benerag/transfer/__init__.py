"""Zero-shot transfer of the frozen source router (Section 4.4; Tables 2, 4, 17, 18; Appendix H.1, H.2, H.6, H.7).

Generator transfer: the router trained on Qwen3.5-9B observations scores the observations of six unseen target
generators (no target-side training), at the frozen source threshold, at exact retrieval budgets and after threshold
recalibration on a few target labels. Dataset transfer: the same frozen routers on unseen QA datasets.

Confidence parsing (``benerag.generation.confidence``), API generation (``benerag.generation.api``) and the source
threshold (``benerag.policy.source_threshold``) are shared with the rest of the package.

Modules:
  targets        target registry, target router texts and branch outcomes from the target generations
  scoring        frozen-checkpoint scores on target texts and their score files
  frozen         frozen operating point and oracle headroom
  budgets        exact-budget paired comparisons between routers
  recalibration  threshold recalibration on target calibration labels
  study          the generator-transfer study over the source and all targets
  seeds          five-seed summary of the frozen-policy transfer gain
  datasets       frozen-router transfer to unseen QA datasets
  report         number formatting and Markdown tables
"""
