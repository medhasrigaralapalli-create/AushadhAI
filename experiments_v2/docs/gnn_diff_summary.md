# GNN + Diffusion - what we did and what we found

**Model in simple words:** Same graph-reading GNN, but the final answer comes from the diffusion step (noise cleaned into a QED value).

**Combination:** GNN encoder + diffusion head  |  **Diffusion used:** Yes

**Task:** predict a molecule's QED (drug-likeness, 0 to 1) from its structure.

**The 5 experiments:** (1) train+test CrossDocked, (2) train+test our PMDM data, (3) train PMDM, test CrossDocked, (4) train CrossDocked, test PMDM, (5) train+test on both mixed.

**Metrics:** MAE, RMSE, R2, Pearson r, Spearman rho (target = QED). MAE/RMSE = average error (lower is better). R2 = how much of the ups and downs of QED the model explains (1.0 = perfect, 0 = no better than guessing the average).

## Results (average over seeds)

| experiment | runs | mae | r2 | r2_std | grade |
|---|---|---|---|---|---|
| Exp 1: CrossDocked -> CrossDocked | 3 | 0.1277 | 0.4163 | 0.0555 | Fair |
| Exp 2: Our PMDM data -> Our PMDM data | 3 | 0.0524 | 0.7961 | 0.0091 | Good |
| Exp 3: Our PMDM data -> CrossDocked | 3 | 0.1521 | 0.0736 | 0.0551 | Poor |
| Exp 4: CrossDocked -> Our PMDM data | 3 | 0.0904 | 0.4519 | 0.0777 | Fair |
| Exp 5: Combined -> Combined | 3 | 0.08 | 0.6369 | 0.0616 | Good |

## In plain words

- Best case: **Exp 2: Our PMDM data -> Our PMDM data** (R2 0.80).
- Hardest case: **Exp 3: Our PMDM data -> CrossDocked** (R2 0.07).
- Experiments 1, 2 and 5 test on the same kind of data the model trained on. Experiments 3 and 4 test on a different dataset, so they show how well the model carries over to new data.

## Where everything is saved

- Results table: `/content/drive/MyDrive/PMDM/aai_large/results/by_model/gnn_diff_results.csv`
- Checkpoints: `/content/drive/MyDrive/PMDM/aai_large/checkpoints/gnn_diff`  (last.pt = resume point, best.pt = best model)
- Predictions: `/content/drive/MyDrive/PMDM/aai_large/results/preds/gnn_diff`