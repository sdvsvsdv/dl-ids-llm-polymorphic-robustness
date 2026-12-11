# Robustness of Deep Learning IDS Against LLM-Generated Polymorphic Attack Traffic

A 7-model intrusion detection benchmark on CIC-IDS2017 (Benign, DoS Hulk, PortScan, BruteForce, 59 flow features). It measures how detection changes on LLM-generated polymorphic variants of attack flows, and how much adversarial retraining recovers.

## Models

All models take the same standardised 59-feature input. Each is trained with seeds 42, 102 and 2025. Neural models share one training recipe: Adam (lr 1e-3), cross-entropy, batch 512, up to 40 epochs, early stopping on validation loss (patience 5).

| Model | Name in code | Design |
|---|---|---|
| Random Forest | `RandomForest` | 150 trees, scikit-learn defaults |
| Multilayer perceptron | `MLP` | Dense 128-64-32, ReLU, dropout 0.3 |
| 1D convolutional network | `CNN1D` | Conv1D(32), max pool, Conv1D(64), max pool, Dense 64 |
| LSTM | `LSTM` | 1 layer, 64 units, features read as a sequence |
| Tabular Transformer (FT-Transformer) | `Transformer` | One learned token per feature plus `[CLS]`; 2 encoder layers (dim 64, 4 heads, FFN 128); classifies from `[CLS]` |
| Feature-correlation graph network | `GNN` | Features are graph nodes; edges start from \|Pearson r\| on the training set and are rescaled by learned gates; 2 residual GCN layers; mean and max pooling. Pure PyTorch |
| Tabular ResNet | `ResNet` | Linear projection (128), 2 pre-activation residual blocks (LayerNorm, Linear, SiLU, dropout, Linear, skip), classification head |

Definitions and the shared training, prediction and metric code are in [`code/ids_common.py`](code/ids_common.py). Notebook 02 writes this file from its `%%writefile` cell, so edit both together.

## Experiments

| ID | Question |
|---|---|
| E1 | How well does each model detect attacks in the original test set? |
| E2 | What happens on held-out LLM-generated variants? |
| E3 | What happens on class-matched scripted (random-scaling) variants? |
| E4 | How much does retraining with 20 % or 50 % of the variant pool recover, and what does it cost on clean data? |

## Notebooks

| Notebook | Output |
|---|---|
| `01_preprocessing.ipynb` | Cleaned splits, scaler, feature roles, project configuration |
| `02_baseline_models.ipynb` | 7 models x 3 seeds, E1 tables and plots |
| `03_llm_variant_generation.ipynb` | `data/variants/llm_variants.csv` and `scripted_variants.csv` |
| `04_robustness_evaluation.ipynb` | Variant validation and split, E2 and E3 per model, class and profile |
| `05_adversarial_retraining.ipynb` | E4, `FINAL_summary_table.csv`, figures 1-3 in `results/figures/` |
| `06_interactive_dashboard.ipynb` | Streamlit dashboard over the saved results and checkpoints |

## Running on Google Colab

1. Copy the project to `MyDrive/IDS_Polymorphic_Project/`.
2. Select a T4 GPU runtime.
3. Run the notebooks in order. The variant files are already generated, so notebook 03 does not need to be re-run.
4. Notebooks 02 and 05 skip runs that are already saved on Drive. Adding a model trains only the missing runs.

## Results

`results/FINAL_summary_table.csv` and `.md` hold mean ± std over three seeds for all seven models across E1-E4. The final report is `Final_Project_Report_IDS_Polymorphic_Robustness.docx`. Per-run metrics are in `results/02_runs`, `04_runs` and `05_runs`; figures are in `results/figures/`.
