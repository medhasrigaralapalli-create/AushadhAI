# GNN + ViT - what we did and what we found

**Model in simple words:** Uses both views of the molecule: the graph (GNN) and the picture (ViT). Their summaries are joined together before predicting QED.

**Combination:** GNN and ViT fused (embeddings joined)  |  **Diffusion used:** No

**Task:** predict a molecule's QED (drug-likeness, 0 to 1) from its structure.

**The 5 experiments:** (1) train+test CrossDocked, (2) train+test our PMDM data, (3) train PMDM, test CrossDocked, (4) train CrossDocked, test PMDM, (5) train+test on both mixed.

**Metrics:** MAE, RMSE, R2, Pearson r, Spearman rho (target = QED). MAE/RMSE = average error (lower is better). R2 = how much of the ups and downs of QED the model explains (1.0 = perfect, 0 = no better than guessing the average).

## Results (average over seeds)

| experiment | runs | mae | r2 | r2_std | grade |
|---|---|---|---|---|---|
| Exp 1: CrossDocked -> CrossDocked | 3 | 0.096 | 0.6362 | 0.0291 | Good |
| Exp 2: Our PMDM data -> Our PMDM data | 3 | 0.0495 | 0.8165 | 0.0248 | Excellent |
| Exp 3: Our PMDM data -> CrossDocked | 3 | 0.1545 | 0.0137 | 0.1053 | Poor |
| Exp 4: CrossDocked -> Our PMDM data | 3 | 0.0856 | 0.5293 | 0.0121 | Good |
| Exp 5: Combined -> Combined | 3 | 0.0674 | 0.7473 | 0.0396 | Good |

## In plain words

- Best case: **Exp 2: Our PMDM data -> Our PMDM data** (R2 0.82).
- Hardest case: **Exp 3: Our PMDM data -> CrossDocked** (R2 0.01).
- Experiments 1, 2 and 5 test on the same kind of data the model trained on. Experiments 3 and 4 test on a different dataset, so they show how well the model carries over to new data.

## Where everything is saved

- Results table: `/content/drive/MyDrive/PMDM/aai_large/results/by_model/gnn_vit_results.csv`
- Checkpoints: `/content/drive/MyDrive/PMDM/aai_large/checkpoints/gnn_vit`  (last.pt = resume point, best.pt = best model)
- Predictions: `/content/drive/MyDrive/PMDM/aai_large/results/preds/gnn_vit`