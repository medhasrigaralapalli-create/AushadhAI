# AushadhAI - final results in plain words

- **Exp 1 (CrossDocked -> CrossDocked):** best was **GNN + ViT** (R2 0.636, MAE 0.0960).
- **Exp 2 (Our PMDM data -> Our PMDM data):** best was **GNN** (R2 0.821, MAE 0.0458).
- **Exp 3 (Our PMDM data -> CrossDocked):** best was **ViT** (R2 0.176, MAE 0.1491).
- **Exp 4 (CrossDocked -> Our PMDM data):** best was **GNN + ViT** (R2 0.529, MAE 0.0856).
- **Exp 5 (Combined -> Combined):** best was **GNN + ViT** (R2 0.747, MAE 0.0674).

## Did adding diffusion help?

- GNN: diffusion did not help on average (change in R2 = -0.021) (difference is smaller than the run-to-run spread, so treat it as no clear difference).
- ViT: diffusion did not help on average (change in R2 = -0.429).
- GNN+ViT: diffusion did not help on average (change in R2 = -0.073).

## ViT vs GNN

- GNN: average R2 over the 5 experiments = 0.495
- ViT: average R2 over the 5 experiments = 0.308
- ViT + Diffusion: average R2 over the 5 experiments = -0.121
- GNN + Diffusion: average R2 over the 5 experiments = 0.475
- GNN + ViT: average R2 over the 5 experiments = 0.549
- GNN + ViT + Diffusion: average R2 over the 5 experiments = 0.476

## Things to say honestly

- Our data is small (a few hundred molecules), so numbers can move between seeds; always quote mean +- std.
- QED is a formula of the molecule's structure, so these models show they learn chemistry, not binding strength.
- 'Diffusion' in the combined models means a diffusion head that turns noise into a QED value. PMDM itself (diffusion alone) generates molecules and does not predict QED, so its results are quoted from the PMDM paper.
- Experiments 3 and 4 (train on one dataset, test on the other) are the real test of whether PMDM data behaves like CrossDocked data.