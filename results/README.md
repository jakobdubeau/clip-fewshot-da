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

## lora_heads.csv

Full-data LoRA heads (`fewshot/lora_sources.py`): the source adapters (DN real, OH Product,
OH Art for the dev pair, OH Clipart for confirmation) and the full-target references (DNx
infograph, DN painting, DNx quickdraw; OH Clipart doubles as the Clipart reference). LoRA rank 8
on vision q/v + a CosineHead from the domain's aware text head, trained on all of the domain's
fit rows: AdamW (no weight decay), lr 1e-4 with cosine decay, batch 64, seed 0. Checkpoint =
best balanced accuracy on the domain's own val split after each epoch (epoch 0 = untrained;
ties to the earlier epoch). No target test rows are read.

Epoch rule: all heads at 10 epochs; DN real and DNx quickdraw picked their last epoch, so all
were retrained once at 20. One row per head per pass; `final = True` marks the 20-epoch heads,
which are the ones used downstream.

Columns: `chosen_epoch`; `val_bacc_epoch0` and `val_bacc_chosen` (val balanced accuracy, %);
`s` (learned cosine scale at the chosen epoch); `minutes` (training time incl. val passes);
`val_e<i>` (val balanced accuracy after epoch i, %; blank past the run's length).

Made by `python -m fewshot.lora_sources table` (reads cached heads only).
