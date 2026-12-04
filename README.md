# Zakat eligibility clustering (MPI)

Clustering of household deprivation data from a Multidimensional Poverty Index (MPI) survey, to find distinct poverty profiles that can guide zakat distribution. The indicators are binary (deprived or not) and include the five Maqasid Syariah dimensions, so the analysis uses methods built for categorical data: latent class analysis, K-Modes and hierarchical clustering with Jaccard distance.

The repository has three parts:

- `notebooks/01_mpi_clustering_analysis.ipynb` runs the full analysis and exports the result tables.
- `app/` is ZE-Workbench, a Streamlit app for exploring the same workflow interactively.
- `src/zakat_mpi/` is the Python package both of them use.

The reasoning behind the method choices is in [docs/methodology.md](docs/methodology.md).

## Project structure

```
├── app/
│   ├── ZE_Workbench.py                  # Streamlit entry point
│   └── pages/
│       └── 1_MPI_Clustering_Analysis.py
├── data/
│   └── raw/
│       └── DATA MPI SPSS.sav            # survey data: 400 households, 22 variables
├── docs/
│   └── methodology.md
├── notebooks/
│   └── 01_mpi_clustering_analysis.ipynb
├── reports/
│   └── tables/                          # tables exported by the notebook
├── src/
│   └── zakat_mpi/
│       ├── config.py                    # project paths
│       ├── dataset.py                   # loading and variable metadata
│       ├── preprocessing.py
│       ├── features.py                  # tetrachoric correlation, MCA, binarisation
│       ├── metrics.py
│       ├── profiling.py                 # item response probabilities, relative risk ratios
│       ├── validation.py                # bootstrap stability, external validation
│       └── models/                      # LCA, K-Modes, hierarchical (Jaccard) and others
├── pyproject.toml
└── requirements.txt
```

## Setup

Requires Python 3.10. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the full environment and installs `zakat_mpi` in editable mode. Keep `streamlit` at the pinned version: the app uses `use_container_width`, which newer Streamlit releases remove.

## Usage

Start the app:

```bash
streamlit run app/ZE_Workbench.py
```

To run the analysis, open the notebook with the `.venv` kernel and run all cells. It writes three tables to `reports/tables/`:

| File | Contents |
| --- | --- |
| `cluster_assignments.csv` | Analysis indicators and the final cluster for each household |
| `item_response_probabilities.csv` | Share of each cluster deprived on each indicator |
| `relative_risk_ratios.csv` | Deprivation rate in each cluster relative to the full sample |

The models use a fixed random seed, so re-running the notebook reproduces these files exactly.

## Workflow

1. **Data audit**: binary deprivation matrix, tetrachoric correlations to flag redundant indicators, and multiple correspondence analysis (MCA).
2. **Clustering**: latent class analysis (number of classes chosen by BIC), K-Modes with Jaccard distance, and hierarchical clustering on Jaccard distances, compared with the adjusted Rand index.
3. **Profiling**: item response probabilities and relative risk ratios for each cluster, read against the Maqasid Syariah dimensions.
4. **Validation**: bootstrap stability and external validation by cross-tabulation.
