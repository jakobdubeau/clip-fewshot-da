# results

Small result tables that are tracked in git. Caches and checkpoints live under `cache/` and are not tracked.

## frozen_k0_report.csv

Frozen CLIP ViT-B/16 features, no target shots (K = 0). Test-split balanced accuracy in %,
rounded to two decimals, for every evaluation pair (`role = eval`) and the dev pair
(`role = dev`, officehome Art -> Product). No test accuracy is computed on the confirmation
targets (officehome Art, RealWorld).

Columns:
- `zero_shot`: the target's domain-aware text head.
- `source_head`: the trained source head S, unchanged.
- `alpha_<a>`: `blend_update(T_target, T_source, S, a)`, i.e.
  norm(T_target) + a * (norm(S) - norm(T_source)). `alpha_0` equals `zero_shot` by construction.
- `target_ref`: the full-target reference head (trained on all target fit rows, epoch picked
  by target val).
- `head_epochs`: training length of the source and reference heads (the epoch rule kept 30).

Made by `python -m fewshot.heads report` at commit `7447eea`.
