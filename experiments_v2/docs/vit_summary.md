# ViT - what we did and what we found

**Model in simple words:** Draws the molecule as a small picture and lets a Vision Transformer 'look' at it (it cuts the picture into patches and learns which patches matter) to predict QED.

**Combination:** ViT only  |  **Diffusion used:** No

**Task:** predict a molecule's QED (drug-likeness, 0 to 1) from its structure.

**The 5 experiments:** (1) train+test CrossDocked, (2) train+test our PMDM data, (3) train PMDM, test CrossDocked, (4) train CrossDocked, test PMDM, (5) train+test on both mixed.

**Metrics:** MAE, RMSE, R2, Pearson r, Spearman rho (target = QED). MAE/RMSE = average error (lower is better). R2 = how much of the ups and downs of QED the model explains (1.0 = perfect, 0 = no better than guessing the average).

## Results (average over seeds)

| experiment | runs | mae | r2 | r2_std | grade |
|---|---|---|---|---|---|
| Exp 1: CrossDocked -> CrossDocked | 3 | 0.1372 | 0.3369 | 0.1016 | Fair |
| Exp 2: Our PMDM data -> Our PMDM data | 3 | 0.0946 | 0.4154 | 0.0576 | Fair |
| Exp 3: Our PMDM data -> CrossDocked | 3 | 0.1491 | 0.1758 | 0.1246 | Poor |
| Exp 4: CrossDocked -> Our PMDM data | 3 | 0.1106 | 0.1795 | 0.0626 | Poor |
| Exp 5: Combined -> Combined | 3 | 0.1077 | 0.4324 | 0.1267 | Fair |

## In plain words

- Best case: **Exp 5: Combined -> Combined** (R2 0.43).
- Hardest case: **Exp 3: Our PMDM data -> CrossDocked** (R2 0.18).
- Experiments 1, 2 and 5 test on the same kind of data the model trained on. Experiments 3 and 4 test on a different dataset, so they show how well the model carries over to new data.

## Where everything is saved

- Results table: `/content/drive/MyDrive/PMDM/aai_large/results/by_model/vit_results.csv`
- Checkpoints: `/content/drive/MyDrive/PMDM/aai_large/checkpoints/vit`  (last.pt = resume point, best.pt = best model)
- Predictions: `/content/drive/MyDrive/PMDM/aai_large/results/preds/vit`