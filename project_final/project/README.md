# NBA Player Performance — ML Pipeline

## Project Description

This project builds a complete machine learning pipeline using the NBA Players dataset. The central question is: can we accurately classify NBA players into performance tiers (LOW / MEDIUM / HIGH scorer) from their season statistics alone, using only features that do not leak the target? The project also explores whether unsupervised role clustering adds predictive value when added to the feature set.

The four tasks run sequentially: exploratory analysis → supervised classification → unsupervised clustering → ensemble learning. Each task produces output files that the next task reads.

---

## Dataset

| Item | Details |
|---|---|
| **Name** | NBA Players Data |
| **Source** | https://www.kaggle.com/datasets/justinas/nba-players-data |
| **License** | CC0: Public Domain |
| **File** | `all_seasons.csv` |
| **Size** | ~12,800 player-season rows, 22 columns |
| **Coverage** | NBA seasons 1996–22 onwards |

---

## Folder Structure

```
project/
├── data/
│   ├── raw/            ← Place all_seasons.csv here before running
│   ├── cleaned.csv     ← Created by T1_EDA.ipynb
│   └── clustered.csv   ← Created by T3_Unsupervised.ipynb
├── notebooks/
│   ├── T1_EDA.ipynb
│   ├── T2_Supervised.ipynb
│   ├── T3_Unsupervised.ipynb
│   └── T4_Ensemble.ipynb
├── models/
│   └── supervised_best.pkl   ← Created by T2_Supervised.ipynb
├── reports/            ← All figures and tables saved here automatically
├── requirements.txt
└── README.md
```

All notebooks use **relative paths** via `pathlib.Path`. No hardcoded paths exist anywhere. The project runs on any machine after download.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## How to Run

1. Download `all_seasons.csv` from the Kaggle link above.
2. Place it at `data/raw/all_seasons.csv`.
3. Run the notebooks **in order** using Kernel → Restart & Run All:

```
1. notebooks/T1_EDA.ipynb          → creates data/cleaned.csv
2. notebooks/T2_Supervised.ipynb   → creates models/supervised_best.pkl
3. notebooks/T3_Unsupervised.ipynb → creates data/clustered.csv
4. notebooks/T4_Ensemble.ipynb     → saves final results to reports/
```

Each notebook must complete before the next one is run.

## Result


| Model                             | Task | Accuracy | Precision | Recall | F1 (weighted) |
| --------------------------------- | ---- | -------: | --------: | -----: | ------------: |
| Logistic Regression               | T2   |   0.9372 |    0.9373 | 0.9372 |    **0.9371** |
| Decision Tree                     | T2   |   0.8670 |    0.8693 | 0.8670 |        0.8673 |
| T2 Baseline (Logistic Regression) | T4   |   0.9372 |    0.9373 | 0.9372 |    **0.9371** |
| Random Forest                     | T4   |   0.9052 |    0.9058 | 0.9052 |        0.9054 |
| Gradient Boosting                 | T4   |   0.9169 |    0.9171 | 0.9169 |        0.9166 |

### Interpretation

The **Logistic Regression baseline** from Task 2 achieved the best overall performance (F1 = 0.9371).  
Among the ensemble models, **Gradient Boosting** performed better than **Random Forest**, but neither model surpassed the baseline.

This indicates that the relationship between the selected features and the scoring tiers is relatively simple, and does not require highly complex models. The ensemble methods added some flexibility but did not provide a performance advantage.


---

## Cluster Visualisation

Four player archetypes were found by clustering: Primary Options, Playmakers, Rim Protectors, and Balanced Contributors.

![Cluster Plot](reports/T3_pca_clusters_labelled.png)

---

## Reports

After running all notebooks, the `reports/` folder will contain:

| File | Description |
|---|---|
| `T1_pts_distribution.png` | Scoring distribution with tier boundaries |
| `T1_age_distribution.png` | Age distribution |
| `T1_correlation_heatmap.png` | Feature correlation matrix |
| `T1_pts_vs_assists.png` | Points vs. assists scatter |
| `T1_height_vs_weight.png` | Physical profile coloured by PPG |
| `T1_avg_pts_by_season.png` | League scoring trend over time |
| `T2_confusion_matrices.png` | Confusion matrices for both T2 models |
| `T2_model_comparison.csv` | T2 model metrics |
| `T3_cluster_selection.png` | Elbow and silhouette plots |
| `T3_pca_clusters_comparison.png` | KMeans vs. Agglomerative PCA scatter |
| `T3_pca_clusters_labelled.png` | Final labelled cluster plot |
| `T3_cluster_centroids_heatmap.png` | Cluster feature centroid heatmap |
| `T4_feature_importance_random_forest.png` | Feature importances for RF and GB |
| `T4_learning_curves.png` | Learning curves |
| `T4_model_comparison_all.csv` | All model results across T2 and T4 |

---

## Notes

- All paths use `pathlib.Path` relative to the project root. No absolute or personal paths exist in any notebook.
- Draft columns in the raw data contain the string `'Undrafted'` — the cleaning code handles this with `pd.to_numeric(..., errors='coerce')`.
- Engineered features (`reb_ast_ratio`, `games_impact`) were designed to contain no information from `pts`, which is the source of the target variable, to avoid data leakage.
