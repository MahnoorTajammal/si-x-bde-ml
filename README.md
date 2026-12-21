# High-Throughput Prediction of Si–X Bond Dissociation Energies via DFT-Trained Machine Learning: From Random Forest to Deep Neural Networks

Code, data and results for the manuscript of the same title (M. Tajammal, K. Ayub).
DOI of this archive: **<add Zenodo DOI after the first release>**

## What is here
```
data/
  Si-Training-Dataset.csv      1,000 training compounds (SMILES, bond_type, BDE_kcal_mol, 17 descriptors)
  Si-Test-Dataset.csv          200 external test compounds (compound_0338 label corrected: 51.63 -> 77.89 kcal/mol)
  mapping/                     the 1,200 generated structures and the DFT job mapping
    silicon_covalent_1200.csv        generated SMILES (first 1,200 in alphabetical order of the generated pool)
    mapping_silicon_fragments.csv    compound -> parent/fragment Gaussian inputs and the Si-X bond type cleaved
    mapping_silicon_parents.csv      number of bonds of each Si-X type per compound
    compound_job_mapping.csv         compound -> Gaussian job file
    silicon_bond_statistics.csv      total bond counts over the 1,200 structures
code/
  generate_dataset.py                    structure generator (substituent enumeration, seed 42)
  common.py                              shared splits, models, metrics (seed 42)
  01_baseline_bootstrap_perclass.py      class-mean baseline, bootstrap CIs, paired tests, per-class metrics, train-vs-CV gap
  02_cv_split_importance_structure.py    repeated CV, structure-cluster CV, identity ablation, permutation importance, structure checks
  03_nested_cv_tuning.py                 nested CV with the reported grids
  04_unambiguous_subset.py               single-site sensitivity analysis
  05_deepnn_repeated_cv_colab.py         Deep NN: seeds, 5x3 CV, permutation importance, SHAP   (PyTorch)
  08_gnn_repeated_cv_colab.py, _gnn_lib.py   GNN: seeds and CV                                 (PyTorch)
  09, 10, 11, 12, 13_*.py                figures and summary tables (manuscript figures 3, 7-9, 11-15)
  07_*.py, update_label_0338.py, ...     helper scripts used for the label check of compound_0338
results/                       all outputs quoted in the manuscript (CSV/JSON) and figures (results/figs)
Si_X_revision_colab.ipynb      Colab notebook that runs everything in order
```

## Reproduce
```
pip install -r requirements.txt
cd code
export SI_DATA=data SI_RES=results       # (Windows: set SI_DATA=data ...)
python 01_baseline_bootstrap_perclass.py
python 02_cv_split_importance_structure.py
python 03_nested_cv_tuning.py RF XGBoost SVR ; python 03_nested_cv_tuning.py MLP
python 04_unambiguous_subset.py
python 05_deepnn_repeated_cv_colab.py   # PyTorch, slow
python 08_gnn_repeated_cv_colab.py      # PyTorch, slow
python 13_repeated_cv_svr_mlp.py ; python 10_make_figures.py ; python 09_cv_parity_figure.py ; python 11_residual_analysis.py ; python 12_manuscript_figures.py
```
Or open `Si_X_revision_colab.ipynb` in Google Colab (GPU runtime), upload the repository as a zip, and run the cells in order.

## Notes
* BDE here is the electronic dissociation energy D_e = E(frag1) + E(frag2) - E(parent) at UCAM-B3LYP/LANL2DZ (Gaussian 16, Rev. A.03), without zero-point or thermal corrections.
* The `QC_*` columns are RDKit Gasteiger-charge descriptors (not DFT orbital properties); `EL_x_electronegativity` and `EL_si_x_radius_sum` are constant within each bond class.
* The compounds are computer-generated and largely hypothetical; the 1,200 structures are the alphabetically first 1,200 of the generated pool, not a random sample.
* Exact numbers can differ slightly between library versions; results in `results/` come from the run reported in the manuscript.

## Licence
Code: MIT. Data and results: CC BY 4.0.

## Authors
* **Mahnoor Tajammal** — Department of Chemistry, COMSATS University, Abbottabad Campus, Abbottabad, 22060, Pakistan (tajammalmahnoor@gmail.com)
* **Khurshid Ayub*** (corresponding author) — Department of Chemistry, COMSATS University, Abbottabad Campus, Abbottabad, 22060, Pakistan (khurshid@cuiatd.edu.pk; ORCID 0000-0003-0990-1860)

## How to cite
Tajammal, M.; Ayub, K. High-Throughput Prediction of Si–X Bond Dissociation Energies via DFT-Trained Machine Learning: From Random Forest to Deep Neural Networks. *(journal, year, DOI — add after publication)*.
Archive: Zenodo DOI **<add after the first release>**.
