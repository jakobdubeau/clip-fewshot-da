# Numbers quoted on the slides

Written by `python -m analysis.figures` from committed files only (no training, no test-data reads). Balanced accuracy in %, differences in balanced-accuracy points (the CSVs store fractions; `frozen_k0_report.csv` is already in %). Line numbers count the CSV header as line 1. CIs are the 95% paired-bootstrap intervals over test images stored in the comparisons CSVs.

| file | last commit |
|---|---|
| `configs/frozen_procedure.toml` | f41c21b |
| `configs/lora_procedure.toml` | 950e2af |
| `results/confirmation_comparisons.csv` | d1d64a1 |
| `results/confirmation_frozen.csv` | d1d64a1 |
| `results/confirmation_lora.csv` | d1d64a1 |
| `results/frozen_comparisons.csv` | 7e5f18b |
| `results/frozen_eval.csv` | 3675660 |
| `results/frozen_k0_report.csv` | 3f5ac7f |
| `results/frozen_robustness.csv` | 3675660 |
| `results/lora_comparisons.csv` | 18e8e53 |
| `results/lora_eval.csv` | 3cc66dc |
| `results/lora_robustness.csv` | 3cc66dc |

## k0_motivation

`figures/k0_motivation.png`: per evaluation pair, the source-trained classifier S and the source update with target prompts (α = 1) minus the zero-shot head, K = 0.

| quantity | value | source |
|---|---|---|
| DNx sketch to infograph | zero-shot 68.76; S 59.03 (-9.73); α=1 62.55 (-6.21) | `results/frozen_k0_report.csv` line 8 |
| DNx painting to quickdraw | zero-shot 23.76; S 16.19 (-7.57); α=1 18.27 (-5.49) | `results/frozen_k0_report.csv` line 7 |
| DN real to painting | zero-shot 80.62; S 75.96 (-4.66); α=1 77.93 (-2.69) | `results/frozen_k0_report.csv` line 4 |
| DN real to clipart | zero-shot 85.27; S 80.64 (-4.63); α=1 82.22 (-3.05) | `results/frozen_k0_report.csv` line 3 |
| DNx real to quickdraw | zero-shot 23.76; S 19.14 (-4.62); α=1 20.74 (-3.02) | `results/frozen_k0_report.csv` line 5 |
| DN real to sketch | zero-shot 80.14; S 76.34 (-3.80); α=1 78.51 (-1.63) | `results/frozen_k0_report.csv` line 2 |
| DNx real to infograph | zero-shot 68.76; S 65.17 (-3.59); α=1 66.76 (-2.00) | `results/frozen_k0_report.csv` line 6 |
| OH Product to Clipart | zero-shot 70.43; S 70.39 (-0.04); α=1 70.36 (-0.07) | `results/frozen_k0_report.csv` line 9 |
| OH RealWorld to Clipart | zero-shot 70.43; S 72.31 (+1.88); α=1 70.99 (+0.56) | `results/frozen_k0_report.csv` line 10 |

## alpha_curves

`figures/alpha_curves.png`: evaluation targets; per-seed balanced accuracy minus α = 0, frozen and LoRA. Quoted: the selected α.

| quantity | value | source |
|---|---|---|
| frozen DNx real to infograph K=1: α=0.25 − α=0 | +0.35 (95% CI -0.01 to +0.69; 3/5 seeds > 0; seeds -0.15 to +1.08) | `results/frozen_comparisons.csv` line 51 |
| frozen DNx real to infograph K=3: α=0.25 − α=0 | +0.32 (95% CI +0.01 to +0.63; 4/5 seeds > 0; seeds -0.27 to +0.80) | `results/frozen_comparisons.csv` line 54 |
| frozen DNx real to infograph K=5: α=0.25 − α=0 | +0.20 (95% CI -0.05 to +0.45; 4/5 seeds > 0; seeds -0.09 to +0.44) | `results/frozen_comparisons.csv` line 57 |
| frozen DNx real to infograph K=10: α=0.25 − α=0 | +0.40 (95% CI +0.09 to +0.70; 5/5 seeds > 0; seeds +0.22 to +0.52) | `results/frozen_comparisons.csv` line 60 |
| lora DNx real to infograph K=1: src_α=0.5 − src_α=0 | +0.16 (95% CI -0.15 to +0.48; 4/5 seeds > 0; seeds -0.05 to +0.36) | `results/lora_comparisons.csv` line 2 |
| lora DNx real to infograph K=3: src_α=0.5 − src_α=0 | -0.01 (95% CI -0.34 to +0.31; 2/5 seeds > 0; seeds -0.53 to +0.84) | `results/lora_comparisons.csv` line 7 |
| lora DNx real to infograph K=5: src_α=0.5 − src_α=0 | +0.10 (95% CI -0.18 to +0.40; 3/5 seeds > 0; seeds -0.67 to +0.70) | `results/lora_comparisons.csv` line 12 |
| lora DNx real to infograph K=10: src_α=0.5 − src_α=0 | +0.31 (95% CI +0.01 to +0.62; 5/5 seeds > 0; seeds +0.03 to +0.62) | `results/lora_comparisons.csv` line 17 |
| frozen DN real to painting K=1: α=0.25 − α=0 | +0.57 (95% CI +0.29 to +0.85; 5/5 seeds > 0; seeds +0.34 to +0.80) | `results/frozen_comparisons.csv` line 27 |
| frozen DN real to painting K=3: α=0.25 − α=0 | +0.44 (95% CI +0.25 to +0.65; 5/5 seeds > 0; seeds +0.26 to +0.84) | `results/frozen_comparisons.csv` line 30 |
| frozen DN real to painting K=5: α=0.25 − α=0 | +0.34 (95% CI +0.15 to +0.55; 4/5 seeds > 0; seeds -0.03 to +0.69) | `results/frozen_comparisons.csv` line 33 |
| frozen DN real to painting K=10: α=0.25 − α=0 | +0.10 (95% CI -0.07 to +0.27; 4/5 seeds > 0; seeds -0.13 to +0.22) | `results/frozen_comparisons.csv` line 36 |
| lora DN real to painting K=1: src_α=0.5 − src_α=0 | +0.34 (95% CI +0.07 to +0.60; 4/5 seeds > 0; seeds -0.05 to +0.51) | `results/lora_comparisons.csv` line 22 |
| lora DN real to painting K=3: src_α=0.5 − src_α=0 | +0.35 (95% CI +0.02 to +0.67; 4/5 seeds > 0; seeds -0.26 to +0.80) | `results/lora_comparisons.csv` line 27 |
| lora DN real to painting K=5: src_α=0.5 − src_α=0 | +0.19 (95% CI -0.02 to +0.40; 4/5 seeds > 0; seeds -0.05 to +0.45) | `results/lora_comparisons.csv` line 32 |
| lora DN real to painting K=10: src_α=0.5 − src_α=0 | +0.38 (95% CI +0.14 to +0.64; 5/5 seeds > 0; seeds +0.08 to +0.76) | `results/lora_comparisons.csv` line 37 |
| frozen DNx real to quickdraw K=1: α=0.25 − α=0 | +0.27 (95% CI +0.16 to +0.37; 5/5 seeds > 0; seeds +0.14 to +0.39) | `results/frozen_comparisons.csv` line 39 |
| frozen DNx real to quickdraw K=3: α=0.25 − α=0 | +0.21 (95% CI +0.11 to +0.31; 5/5 seeds > 0; seeds +0.06 to +0.40) | `results/frozen_comparisons.csv` line 42 |
| frozen DNx real to quickdraw K=5: α=0.25 − α=0 | +0.07 (95% CI -0.03 to +0.16; 4/5 seeds > 0; seeds -0.09 to +0.17) | `results/frozen_comparisons.csv` line 45 |
| frozen DNx real to quickdraw K=10: α=0.25 − α=0 | -0.06 (95% CI -0.14 to +0.03; 1/5 seeds > 0; seeds -0.16 to +0.05) | `results/frozen_comparisons.csv` line 48 |
| lora DNx real to quickdraw K=1: src_α=0.5 − src_α=0 | +0.06 (95% CI -0.12 to +0.24; 4/5 seeds > 0; seeds -0.33 to +0.42) | `results/lora_comparisons.csv` line 42 |
| lora DNx real to quickdraw K=3: src_α=0.5 − src_α=0 | -0.23 (95% CI -0.41 to -0.05; 1/5 seeds > 0; seeds -0.49 to +0.06) | `results/lora_comparisons.csv` line 47 |
| lora DNx real to quickdraw K=5: src_α=0.5 − src_α=0 | -0.16 (95% CI -0.35 to +0.02; 0/5 seeds > 0; seeds -0.39 to -0.10) | `results/lora_comparisons.csv` line 52 |
| lora DNx real to quickdraw K=10: src_α=0.5 − src_α=0 | -0.23 (95% CI -0.41 to -0.04; 0/5 seeds > 0; seeds -0.54 to -0.00) | `results/lora_comparisons.csv` line 57 |
| frozen OH Product to Clipart K=1: α=0.25 − α=0 | +0.54 (95% CI +0.09 to +0.99; 4/5 seeds > 0; seeds -0.11 to +1.28) | `results/frozen_comparisons.csv` line 87 |
| frozen OH Product to Clipart K=3: α=0.25 − α=0 | +0.37 (95% CI +0.02 to +0.72; 4/5 seeds > 0; seeds -0.07 to +0.74) | `results/frozen_comparisons.csv` line 90 |
| frozen OH Product to Clipart K=5: α=0.25 − α=0 | +0.45 (95% CI +0.14 to +0.78; 5/5 seeds > 0; seeds +0.01 to +0.95) | `results/frozen_comparisons.csv` line 93 |
| frozen OH Product to Clipart K=10: α=0.25 − α=0 | +0.30 (95% CI +0.02 to +0.60; 4/5 seeds > 0; seeds -0.08 to +0.86) | `results/frozen_comparisons.csv` line 96 |
| lora OH Product to Clipart K=1: src_α=0.5 − src_α=0 | +0.27 (95% CI -0.14 to +0.68; 4/5 seeds > 0; seeds -0.72 to +0.76) | `results/lora_comparisons.csv` line 62 |
| lora OH Product to Clipart K=3: src_α=0.5 − src_α=0 | +0.24 (95% CI -0.11 to +0.60; 3/5 seeds > 0; seeds -0.09 to +0.53) | `results/lora_comparisons.csv` line 67 |
| lora OH Product to Clipart K=5: src_α=0.5 − src_α=0 | +0.17 (95% CI -0.18 to +0.54; 2/5 seeds > 0; seeds -0.39 to +0.89) | `results/lora_comparisons.csv` line 72 |
| lora OH Product to Clipart K=10: src_α=0.5 − src_α=0 | -0.11 (95% CI -0.37 to +0.15; 3/5 seeds > 0; seeds -0.34 to +0.07) | `results/lora_comparisons.csv` line 77 |

## alpha_curves_confirmation

`figures/alpha_curves_confirmation.png`: confirmation targets; as alpha_curves. Quoted: the selected α.

| quantity | value | source |
|---|---|---|
| frozen OH Clipart to Art K=1: α=0.25 − α=0 | +1.56 (95% CI +0.56 to +2.61; 5/5 seeds > 0; seeds +0.53 to +3.09) | `results/confirmation_comparisons.csv` line 3 |
| frozen OH Clipart to Art K=3: α=0.25 − α=0 | +0.33 (95% CI -0.53 to +1.26; 2/5 seeds > 0; seeds -0.85 to +1.33) | `results/confirmation_comparisons.csv` line 6 |
| frozen OH Clipart to Art K=5: α=0.25 − α=0 | +0.57 (95% CI -0.24 to +1.43; 5/5 seeds > 0; seeds +0.04 to +1.08) | `results/confirmation_comparisons.csv` line 9 |
| frozen OH Clipart to Art K=10: α=0.25 − α=0 | +0.53 (95% CI -0.07 to +1.21; 4/5 seeds > 0; seeds -0.09 to +0.94) | `results/confirmation_comparisons.csv` line 12 |
| lora OH Clipart to Art K=1: src_α=0.5 − src_α=0 | +0.43 (95% CI -0.32 to +1.22; 2/3 seeds > 0; seeds -0.75 to +1.06) | `results/confirmation_comparisons.csv` line 26 |
| lora OH Clipart to Art K=3: src_α=0.5 − src_α=0 | +0.49 (95% CI -0.28 to +1.30; 2/3 seeds > 0; seeds -0.22 to +0.98) | `results/confirmation_comparisons.csv` line 31 |
| lora OH Clipart to Art K=5: src_α=0.5 − src_α=0 | +0.05 (95% CI -0.62 to +0.73; 2/3 seeds > 0; seeds -0.86 to +0.56) | `results/confirmation_comparisons.csv` line 36 |
| lora OH Clipart to Art K=10: src_α=0.5 − src_α=0 | +0.25 (95% CI -0.40 to +0.97; 2/3 seeds > 0; seeds -0.23 to +0.74) | `results/confirmation_comparisons.csv` line 41 |
| frozen OH Clipart to RealWorld K=1: α=0.25 − α=0 | +0.88 (95% CI +0.25 to +1.51; 5/5 seeds > 0; seeds +0.44 to +1.22) | `results/confirmation_comparisons.csv` line 15 |
| frozen OH Clipart to RealWorld K=3: α=0.25 − α=0 | +0.76 (95% CI +0.31 to +1.20; 5/5 seeds > 0; seeds +0.60 to +1.03) | `results/confirmation_comparisons.csv` line 18 |
| frozen OH Clipart to RealWorld K=5: α=0.25 − α=0 | +0.36 (95% CI -0.02 to +0.76; 3/5 seeds > 0; seeds -0.14 to +1.77) | `results/confirmation_comparisons.csv` line 21 |
| frozen OH Clipart to RealWorld K=10: α=0.25 − α=0 | +0.07 (95% CI -0.30 to +0.46; 4/5 seeds > 0; seeds -0.66 to +0.49) | `results/confirmation_comparisons.csv` line 24 |
| lora OH Clipart to RealWorld K=1: src_α=0.5 − src_α=0 | +1.06 (95% CI +0.63 to +1.55; 3/3 seeds > 0; seeds +0.20 to +1.68) | `results/confirmation_comparisons.csv` line 46 |
| lora OH Clipart to RealWorld K=3: src_α=0.5 − src_α=0 | +0.16 (95% CI -0.19 to +0.54; 2/3 seeds > 0; seeds -0.11 to +0.44) | `results/confirmation_comparisons.csv` line 51 |
| lora OH Clipart to RealWorld K=5: src_α=0.5 − src_α=0 | +0.30 (95% CI -0.14 to +0.75; 3/3 seeds > 0; seeds +0.18 to +0.41) | `results/confirmation_comparisons.csv` line 56 |
| lora OH Clipart to RealWorld K=10: src_α=0.5 − src_α=0 | +0.09 (95% CI -0.25 to +0.45; 1/3 seeds > 0; seeds -0.06 to +0.38) | `results/confirmation_comparisons.csv` line 61 |

## lora_vs_frozen

`figures/lora_vs_frozen.png`: LoRA src_α = 0 minus frozen α = 0, evaluation and confirmation pairs.

| quantity | value | source |
|---|---|---|
| DNx real to infograph K=1 | +1.82 (95% CI +1.23 to +2.41; 5/5 seeds > 0; seeds +0.68 to +2.78) | `results/lora_comparisons.csv` line 6 |
| DNx real to infograph K=3 | +2.77 (95% CI +2.03 to +3.55; 5/5 seeds > 0; seeds +2.31 to +3.13) | `results/lora_comparisons.csv` line 11 |
| DNx real to infograph K=5 | +2.58 (95% CI +1.81 to +3.40; 5/5 seeds > 0; seeds +1.73 to +3.33) | `results/lora_comparisons.csv` line 16 |
| DNx real to infograph K=10 | +3.32 (95% CI +2.43 to +4.28; 5/5 seeds > 0; seeds +2.38 to +4.13) | `results/lora_comparisons.csv` line 21 |
| DN real to painting K=1 | +1.70 (95% CI +1.21 to +2.17; 5/5 seeds > 0; seeds +0.98 to +2.87) | `results/lora_comparisons.csv` line 26 |
| DN real to painting K=3 | +2.30 (95% CI +1.69 to +2.94; 5/5 seeds > 0; seeds +1.67 to +3.07) | `results/lora_comparisons.csv` line 31 |
| DN real to painting K=5 | +1.88 (95% CI +1.27 to +2.48; 5/5 seeds > 0; seeds +1.49 to +2.46) | `results/lora_comparisons.csv` line 36 |
| DN real to painting K=10 | +1.72 (95% CI +1.12 to +2.33; 5/5 seeds > 0; seeds +1.05 to +2.29) | `results/lora_comparisons.csv` line 41 |
| DNx real to quickdraw K=1 | +5.06 (95% CI +4.63 to +5.47; 5/5 seeds > 0; seeds +3.92 to +5.75) | `results/lora_comparisons.csv` line 46 |
| DNx real to quickdraw K=3 | +4.61 (95% CI +4.09 to +5.08; 5/5 seeds > 0; seeds +4.18 to +5.08) | `results/lora_comparisons.csv` line 51 |
| DNx real to quickdraw K=5 | +4.94 (95% CI +4.45 to +5.44; 5/5 seeds > 0; seeds +3.87 to +6.06) | `results/lora_comparisons.csv` line 56 |
| DNx real to quickdraw K=10 | +1.49 (95% CI +0.93 to +2.03; 5/5 seeds > 0; seeds +0.71 to +2.21) | `results/lora_comparisons.csv` line 61 |
| OH Product to Clipart K=1 | +3.69 (95% CI +2.43 to +4.91; 5/5 seeds > 0; seeds +2.07 to +5.23) | `results/lora_comparisons.csv` line 66 |
| OH Product to Clipart K=3 | +4.71 (95% CI +3.31 to +6.04; 5/5 seeds > 0; seeds +2.92 to +6.00) | `results/lora_comparisons.csv` line 71 |
| OH Product to Clipart K=5 | +3.65 (95% CI +2.38 to +5.02; 5/5 seeds > 0; seeds +1.76 to +4.64) | `results/lora_comparisons.csv` line 76 |
| OH Product to Clipart K=10 | +3.53 (95% CI +2.14 to +4.98; 5/5 seeds > 0; seeds +2.42 to +4.91) | `results/lora_comparisons.csv` line 81 |
| OH Clipart to Art K=1 | +1.90 (95% CI +0.72 to +3.01; 2/3 seeds > 0; seeds -0.37 to +3.26) | `results/confirmation_comparisons.csv` line 30 |
| OH Clipart to Art K=3 | +2.17 (95% CI +0.59 to +3.78; 3/3 seeds > 0; seeds +0.94 to +2.96) | `results/confirmation_comparisons.csv` line 35 |
| OH Clipart to Art K=5 | +2.34 (95% CI +0.91 to +3.81; 3/3 seeds > 0; seeds +1.84 to +3.23) | `results/confirmation_comparisons.csv` line 40 |
| OH Clipart to Art K=10 | +1.30 (95% CI -0.22 to +2.79; 3/3 seeds > 0; seeds +0.39 to +2.21) | `results/confirmation_comparisons.csv` line 45 |
| OH Clipart to RealWorld K=1 | +0.83 (95% CI +0.06 to +1.63; 3/3 seeds > 0; seeds +0.30 to +1.75) | `results/confirmation_comparisons.csv` line 50 |
| OH Clipart to RealWorld K=3 | +2.03 (95% CI +1.20 to +2.94; 3/3 seeds > 0; seeds +1.91 to +2.14) | `results/confirmation_comparisons.csv` line 55 |
| OH Clipart to RealWorld K=5 | +1.07 (95% CI +0.03 to +2.15; 3/3 seeds > 0; seeds +0.04 to +2.40) | `results/confirmation_comparisons.csv` line 60 |
| OH Clipart to RealWorld K=10 | +0.93 (95% CI -0.16 to +2.02; 3/3 seeds > 0; seeds +0.73 to +1.09) | `results/confirmation_comparisons.csv` line 65 |

## text_init

`figures/text_init.png`: LoRA random classifier vs text-initialized classifier (src_α = 0), K = 1 and K = 10.

| quantity | value | source |
|---|---|---|
| DNx real to infograph K=1 | random 11.71 (seeds 10.38–12.90, n=5); src_α=0 69.52 (seeds 68.06–70.28, n=5); difference +57.81 | `results/lora_eval.csv` lines 4, 11, 12, 19, 20, 27, 28, 35, 36, 43 |
| DN real to painting K=1 | random 20.46 (seeds 19.36–21.26, n=5); src_α=0 81.92 (seeds 81.48–82.65, n=5); difference +61.46 | `results/lora_eval.csv` lines 166, 173, 174, 181, 182, 189, 190, 197, 198, 205 |
| DNx real to quickdraw K=1 | random 14.09 (seeds 12.88–15.18, n=5); src_α=0 35.38 (seeds 34.46–36.28, n=5); difference +21.30 | `results/lora_eval.csv` lines 328, 335, 336, 343, 344, 351, 352, 359, 360, 367 |
| OH Product to Clipart K=1 | random 22.79 (seeds 20.69–25.35, n=5); src_α=0 74.76 (seeds 74.01–75.77, n=5); difference +51.97 | `results/lora_eval.csv` lines 490, 497, 498, 505, 506, 513, 514, 521, 522, 529 |
| OH Clipart to Art K=1 | random 17.55 (seeds 15.94–20.35, n=3); src_α=0 81.94 (seeds 81.66–82.36, n=3); difference +64.39 | `results/confirmation_lora.csv` lines 4, 11, 12, 19, 20, 27 |
| OH Clipart to RealWorld K=1 | random 30.26 (seeds 28.22–32.81, n=3); src_α=0 88.87 (seeds 88.19–89.40, n=3); difference +58.61 | `results/confirmation_lora.csv` lines 102, 109, 110, 117, 118, 125 |
| DNx real to infograph K=10 | random 53.39 (seeds 52.58–54.02, n=5); src_α=0 73.08 (seeds 72.21–73.66, n=5); difference +19.69 | `results/lora_eval.csv` lines 124, 131, 132, 139, 140, 147, 148, 155, 156, 163 |
| DN real to painting K=10 | random 69.12 (seeds 68.19–69.53, n=5); src_α=0 85.60 (seeds 85.10–86.15, n=5); difference +16.48 | `results/lora_eval.csv` lines 286, 293, 294, 301, 302, 309, 310, 317, 318, 325 |
| DNx real to quickdraw K=10 | random 40.71 (seeds 39.90–41.31, n=5); src_α=0 49.12 (seeds 48.71–49.76, n=5); difference +8.41 | `results/lora_eval.csv` lines 448, 455, 456, 463, 464, 471, 472, 479, 480, 487 |
| OH Product to Clipart K=10 | random 70.75 (seeds 70.40–71.57, n=5); src_α=0 81.68 (seeds 80.22–82.85, n=5); difference +10.93 | `results/lora_eval.csv` lines 610, 617, 618, 625, 626, 633, 634, 641, 642, 649 |
| OH Clipart to Art K=10 | random 70.77 (seeds 69.84–71.75, n=3); src_α=0 84.80 (seeds 83.88–85.32, n=3); difference +14.03 | `results/confirmation_lora.csv` lines 76, 83, 84, 91, 92, 99 |
| OH Clipart to RealWorld K=10 | random 79.14 (seeds 77.97–79.86, n=3); src_α=0 91.44 (seeds 90.94–91.80, n=3); difference +12.30 | `results/confirmation_lora.csv` lines 174, 181, 182, 189, 190, 197 |

## diagnostic

`figures/diagnostic.png`: LoRA src_α = 1 minus sequential, DomainNet vs Office-Home pairs.

| quantity | value | source |
|---|---|---|
| DNx real to infograph K=1 | +0.55 (95% CI -0.11 to +1.23; 4/5 seeds > 0; seeds -0.09 to +1.28) | `results/lora_comparisons.csv` line 5 |
| DNx real to infograph K=3 | +0.44 (95% CI -0.22 to +1.06; 5/5 seeds > 0; seeds +0.06 to +0.95) | `results/lora_comparisons.csv` line 10 |
| DNx real to infograph K=5 | +0.38 (95% CI -0.20 to +0.97; 3/5 seeds > 0; seeds -1.08 to +1.20) | `results/lora_comparisons.csv` line 15 |
| DNx real to infograph K=10 | +0.49 (95% CI -0.17 to +1.18; 5/5 seeds > 0; seeds +0.29 to +0.72) | `results/lora_comparisons.csv` line 20 |
| DN real to painting K=1 | +1.09 (95% CI +0.51 to +1.70; 5/5 seeds > 0; seeds +0.75 to +1.87) | `results/lora_comparisons.csv` line 25 |
| DN real to painting K=3 | +1.05 (95% CI +0.46 to +1.66; 5/5 seeds > 0; seeds +0.19 to +1.62) | `results/lora_comparisons.csv` line 30 |
| DN real to painting K=5 | +0.25 (95% CI -0.21 to +0.75; 4/5 seeds > 0; seeds -0.08 to +0.61) | `results/lora_comparisons.csv` line 35 |
| DN real to painting K=10 | +0.63 (95% CI +0.09 to +1.18; 5/5 seeds > 0; seeds +0.10 to +1.10) | `results/lora_comparisons.csv` line 40 |
| DNx real to quickdraw K=1 | -0.34 (95% CI -0.61 to -0.09; 2/5 seeds > 0; seeds -0.89 to +0.10) | `results/lora_comparisons.csv` line 45 |
| DNx real to quickdraw K=3 | -0.21 (95% CI -0.49 to +0.05; 0/5 seeds > 0; seeds -0.34 to -0.10) | `results/lora_comparisons.csv` line 50 |
| DNx real to quickdraw K=5 | +0.07 (95% CI -0.23 to +0.34; 3/5 seeds > 0; seeds -0.23 to +0.44) | `results/lora_comparisons.csv` line 55 |
| DNx real to quickdraw K=10 | +0.40 (95% CI +0.11 to +0.66; 5/5 seeds > 0; seeds +0.20 to +0.53) | `results/lora_comparisons.csv` line 60 |
| OH Product to Clipart K=1 | -0.71 (95% CI -1.38 to -0.05; 1/5 seeds > 0; seeds -1.86 to +0.75) | `results/lora_comparisons.csv` line 65 |
| OH Product to Clipart K=3 | -0.15 (95% CI -0.67 to +0.37; 2/5 seeds > 0; seeds -0.70 to +0.56) | `results/lora_comparisons.csv` line 70 |
| OH Product to Clipart K=5 | -0.09 (95% CI -0.65 to +0.44; 3/5 seeds > 0; seeds -1.21 to +0.83) | `results/lora_comparisons.csv` line 75 |
| OH Product to Clipart K=10 | -0.18 (95% CI -0.66 to +0.27; 3/5 seeds > 0; seeds -0.70 to +0.25) | `results/lora_comparisons.csv` line 80 |
| OH Clipart to Art (confirmation) K=1 | -0.13 (95% CI -1.73 to +1.37; 2/3 seeds > 0; seeds -1.14 to +0.61) | `results/confirmation_comparisons.csv` line 29 |
| OH Clipart to Art (confirmation) K=3 | +0.10 (95% CI -1.16 to +1.37; 2/3 seeds > 0; seeds -0.94 to +0.95) | `results/confirmation_comparisons.csv` line 34 |
| OH Clipart to Art (confirmation) K=5 | -0.53 (95% CI -1.79 to +0.61; 1/3 seeds > 0; seeds -2.13 to +0.91) | `results/confirmation_comparisons.csv` line 39 |
| OH Clipart to Art (confirmation) K=10 | -0.10 (95% CI -1.36 to +1.17; 2/3 seeds > 0; seeds -0.98 to +0.35) | `results/confirmation_comparisons.csv` line 44 |
| OH Clipart to RealWorld (confirmation) K=1 | -0.45 (95% CI -1.25 to +0.39; 0/3 seeds > 0; seeds -0.91 to -0.15) | `results/confirmation_comparisons.csv` line 49 |
| OH Clipart to RealWorld (confirmation) K=3 | -1.01 (95% CI -1.81 to -0.22; 1/3 seeds > 0; seeds -2.01 to +0.15) | `results/confirmation_comparisons.csv` line 54 |
| OH Clipart to RealWorld (confirmation) K=5 | -0.90 (95% CI -1.66 to -0.15; 0/3 seeds > 0; seeds -1.23 to -0.57) | `results/confirmation_comparisons.csv` line 59 |
| OH Clipart to RealWorld (confirmation) K=10 | -0.64 (95% CI -1.33 to -0.03; 0/3 seeds > 0; seeds -0.81 to -0.48) | `results/confirmation_comparisons.csv` line 64 |

## quickdraw_schedule

`figures/quickdraw_schedule.png`: DNx real to quickdraw, dev-selected vs robustness schedule, α = 0 and the selected α.

| quantity | value | source |
|---|---|---|
| frozen dev schedule, α=0, K=1 | 30.32 (seeds 28.94–31.46, n=5) | `results/frozen_eval.csv` lines 426, 433, 440, 447, 454 |
| frozen dev schedule, α=0, K=3 | 37.30 (seeds 36.72–38.39, n=5) | `results/frozen_eval.csv` lines 461, 468, 475, 482, 489 |
| frozen dev schedule, α=0, K=5 | 41.62 (seeds 40.72–42.45, n=5) | `results/frozen_eval.csv` lines 496, 503, 510, 517, 524 |
| frozen dev schedule, α=0, K=10 | 47.62 (seeds 46.51–48.50, n=5) | `results/frozen_eval.csv` lines 531, 538, 545, 552, 559 |
| frozen dev schedule, α=0.25, K=1 | 30.59 (seeds 29.33–31.79, n=5) | `results/frozen_eval.csv` lines 427, 434, 441, 448, 455 |
| frozen dev schedule, α=0.25, K=3 | 37.51 (seeds 36.78–38.64, n=5) | `results/frozen_eval.csv` lines 462, 469, 476, 483, 490 |
| frozen dev schedule, α=0.25, K=5 | 41.68 (seeds 40.80–42.37, n=5) | `results/frozen_eval.csv` lines 497, 504, 511, 518, 525 |
| frozen dev schedule, α=0.25, K=10 | 47.57 (seeds 46.56–48.47, n=5) | `results/frozen_eval.csv` lines 532, 539, 546, 553, 560 |
| frozen robustness schedule, α=0, K=1 | 27.78 (seeds 26.07–28.74, n=5) | `results/frozen_robustness.csv` lines 3, 10, 17, 24, 31 |
| frozen robustness schedule, α=0, K=3 | 36.51 (seeds 35.86–37.63, n=5) | `results/frozen_robustness.csv` lines 38, 45, 52, 59, 66 |
| frozen robustness schedule, α=0, K=5 | 41.06 (seeds 40.29–41.96, n=5) | `results/frozen_robustness.csv` lines 73, 80, 87, 94, 101 |
| frozen robustness schedule, α=0, K=10 | 47.10 (seeds 46.01–47.85, n=5) | `results/frozen_robustness.csv` lines 108, 115, 122, 129, 136 |
| frozen robustness schedule, α=0.25, K=1 | 28.13 (seeds 26.50–29.06, n=5) | `results/frozen_robustness.csv` lines 4, 11, 18, 25, 32 |
| frozen robustness schedule, α=0.25, K=3 | 36.64 (seeds 36.01–37.75, n=5) | `results/frozen_robustness.csv` lines 39, 46, 53, 60, 67 |
| frozen robustness schedule, α=0.25, K=5 | 41.08 (seeds 40.27–41.96, n=5) | `results/frozen_robustness.csv` lines 74, 81, 88, 95, 102 |
| frozen robustness schedule, α=0.25, K=10 | 47.07 (seeds 45.95–47.93, n=5) | `results/frozen_robustness.csv` lines 109, 116, 123, 130, 137 |
| frozen zero-shot | 23.76 | `results/frozen_eval.csv` line 425 |
| lora dev schedule, src_α=0, K=1 | 35.38 (seeds 34.46–36.28, n=5) | `results/lora_eval.csv` lines 328, 336, 344, 352, 360 |
| lora dev schedule, src_α=0, K=3 | 41.91 (seeds 41.40–42.87, n=5) | `results/lora_eval.csv` lines 368, 376, 384, 392, 400 |
| lora dev schedule, src_α=0, K=5 | 46.56 (seeds 45.40–47.30, n=5) | `results/lora_eval.csv` lines 408, 416, 424, 432, 440 |
| lora dev schedule, src_α=0, K=10 | 49.12 (seeds 48.71–49.76, n=5) | `results/lora_eval.csv` lines 448, 456, 464, 472, 480 |
| lora dev schedule, src_α=0.5, K=1 | 35.45 (seeds 34.88–36.31, n=5) | `results/lora_eval.csv` lines 330, 338, 346, 354, 362 |
| lora dev schedule, src_α=0.5, K=3 | 41.68 (seeds 41.19–42.52, n=5) | `results/lora_eval.csv` lines 370, 378, 386, 394, 402 |
| lora dev schedule, src_α=0.5, K=5 | 46.40 (seeds 45.30–47.21, n=5) | `results/lora_eval.csv` lines 410, 418, 426, 434, 442 |
| lora dev schedule, src_α=0.5, K=10 | 48.89 (seeds 48.67–49.43, n=5) | `results/lora_eval.csv` lines 450, 458, 466, 474, 482 |
| lora robustness schedule, src_α=0, K=1 | 34.48 (seeds 33.56–35.44, n=3) | `results/lora_robustness.csv` lines 4, 12, 20 |
| lora robustness schedule, src_α=0, K=3 | 43.39 (seeds 43.10–43.78, n=3) | `results/lora_robustness.csv` lines 28, 36, 44 |
| lora robustness schedule, src_α=0, K=5 | 49.50 (seeds 48.78–50.01, n=3) | `results/lora_robustness.csv` lines 52, 60, 68 |
| lora robustness schedule, src_α=0, K=10 | 54.94 (seeds 53.90–55.71, n=3) | `results/lora_robustness.csv` lines 76, 84, 92 |
| lora robustness schedule, src_α=0.5, K=1 | 34.83 (seeds 34.17–35.20, n=3) | `results/lora_robustness.csv` lines 6, 14, 22 |
| lora robustness schedule, src_α=0.5, K=3 | 43.98 (seeds 43.72–44.39, n=3) | `results/lora_robustness.csv` lines 30, 38, 46 |
| lora robustness schedule, src_α=0.5, K=5 | 49.26 (seeds 48.43–50.10, n=3) | `results/lora_robustness.csv` lines 54, 62, 70 |
| lora robustness schedule, src_α=0.5, K=10 | 54.81 (seeds 54.41–55.30, n=3) | `results/lora_robustness.csv` lines 78, 86, 94 |
| lora zero-shot | 23.76 | `results/lora_eval.csv` line 326 |
