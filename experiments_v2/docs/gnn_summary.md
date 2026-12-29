# GNN - what we did and what we found

**Model in simple words:** Reads the molecule as a graph (atoms = dots, bonds = lines) and predicts QED. This is the model you already built; we re-run it here so it is scored exactly like the others.

**Combination:** GNN only  |  **Diffusion used:** No

**Task:** predict a molecule's QED (drug-likeness, 0 to 1) from its structure.

**The 5 experiments:** (1) train+test CrossDocked, (2) train+test our PMDM data, (3) train PMDM, test CrossDocked, (4) train CrossDocked, test PMDM, (5) train+test on both mixed.

**Metrics:** MAE, RMSE, R2, Pearson r, Spearman rho (target = QED). MAE/RMSE = average error (lower is better). R2 = how much of the ups and downs of QED the model explains (1.0 = perfect, 0 = no better than guessing the average).

## Results (average over seeds)

| experiment | runs | mae | r2 | r2_std | grade |
|---|---|---|---|---|---|
| Exp 1: CrossDocked -> CrossDocked | 3 | 0.1121 | 0.4925 | 0.0652 | Fair |
| Exp 2: Our PMDM data -> Our PMDM data | 3 | 0.0458 | 0.8215 | 0.036 | Excellent |
| Exp 3: Our PMDM data -> CrossDocked | 3 | 0.1556 | 0.0011 | 0.0387 | Poor |
| Exp 4: CrossDocked -> Our PMDM data | 3 | 0.0907 | 0.4501 | 0.0512 | Fair |
| Exp 5: Combined -> Combined | 3 | 0.0707 | 0.7123 | 0.0146 | Good |

## In plain words

- Best case: **Exp 2: Our PMDM data -> Our PMDM data** (R2 0.82).
- Hardest case: **Exp 3: Our PMDM data -> CrossDocked** (R2 0.00).
- Experiments 1, 2 and 5 test on the same kind of data the model trained on. Experiments 3 and 4 test on a different dataset, so they show how well the model carries over to new data.

## Where everything is saved

- Results table: `/content/drive/MyDrive/PMDM/aai_large/results/by_model/gnn_results.csv`
- Checkpoints: `/content/drive/MyDrive/PMDM/aai_large/checkpoints/gnn`  (last.pt = resume point, best.pt = best model)
- Predictions: `/content/drive/MyDrive/PMDM/aai_large/results/preds/gnn`