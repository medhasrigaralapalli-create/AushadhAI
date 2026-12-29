# ViT + Diffusion - what we did and what we found

**Model in simple words:** Same picture-reading ViT, but the final answer comes from a diffusion step: start from random noise and clean it up, guided by the molecule, until it becomes a QED value.

**Combination:** ViT encoder + diffusion head  |  **Diffusion used:** Yes

**Task:** predict a molecule's QED (drug-likeness, 0 to 1) from its structure.

**The 5 experiments:** (1) train+test CrossDocked, (2) train+test our PMDM data, (3) train PMDM, test CrossDocked, (4) train CrossDocked, test PMDM, (5) train+test on both mixed.

**Metrics:** MAE, RMSE, R2, Pearson r, Spearman rho (target = QED). MAE/RMSE = average error (lower is better). R2 = how much of the ups and downs of QED the model explains (1.0 = perfect, 0 = no better than guessing the average).

## Results (average over seeds)

| experiment | runs | mae | r2 | r2_std | grade |
|---|---|---|---|---|---|
| Exp 1: CrossDocked -> CrossDocked | 3 | 0.191 | -0.2182 | 0.0935 | Poor |
| Exp 2: Our PMDM data -> Our PMDM data | 3 | 0.1164 | 0.0512 | 0.2502 | Poor |
| Exp 3: Our PMDM data -> CrossDocked | 3 | 0.1782 | -0.1527 | 0.1741 | Poor |
| Exp 4: CrossDocked -> Our PMDM data | 3 | 0.1584 | -0.5168 | 0.2726 | Poor |
| Exp 5: Combined -> Combined | 3 | 0.1264 | 0.2297 | 0.1372 | Poor |

## In plain words

- Best case: **Exp 5: Combined -> Combined** (R2 0.23).
- Hardest case: **Exp 4: CrossDocked -> Our PMDM data** (R2 -0.52).
- Experiments 1, 2 and 5 test on the same kind of data the model trained on. Experiments 3 and 4 test on a different dataset, so they show how well the model carries over to new data.

## Where everything is saved

- Results table: `/content/drive/MyDrive/PMDM/aai_large/results/by_model/vit_diff_results.csv`
- Checkpoints: `/content/drive/MyDrive/PMDM/aai_large/checkpoints/vit_diff`  (last.pt = resume point, best.pt = best model)
- Predictions: `/content/drive/MyDrive/PMDM/aai_large/results/preds/vit_diff`