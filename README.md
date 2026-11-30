# Superhero Intelligence System — Assignment 03

Can six ability scores tell a hero from a villain? Classification (Baseline, Decision Tree, KNN), clustering (K-Means, Agglomerative Ward) and two small neural networks on the Hugging Face Superheroes dataset.

## Layout

```text
superhero_project.ipynb   main submission: every graph G1–G16, table T1–T11 and answer Q1–Q12, in brief order
run_assignment.py         one step per section; run it directly to regenerate everything
src/superhero_ml/         cleaning (data.py), models (models.py), metrics, plots, captions and answers (report.py), checks
data/                     train.csv and test.csv (see below)
artifacts/                generated graphs (G*.png), tables (T*.csv), report.md and validation.json
diagrams/                 G12 architecture diagram (draw.io source); export it as G12_architectures.png here and the run uses it
tests/                    unit tests for the cleaning rules, metrics and grids
```

## Data

Download the two files from the dataset page and put them in `data/`, without changing them:

- https://huggingface.co/datasets/jrtec/Superheroes/resolve/main/train.csv
- https://huggingface.co/datasets/jrtec/Superheroes/resolve/main/test.csv

They are read with `pd.read_csv("data/train.csv")` and `pd.read_csv("data/test.csv")`. The files are never merged and no extra train/test split is made (the networks' 80/20 validation split comes from train.csv only, as the brief requires).

## Run

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace superhero_project.ipynb
```

On Windows, if TensorFlow fails to install with a "Long Path" error (common inside OneDrive folders), create the virtual environment at a short path instead, e.g. `python -m venv C:\venvs\shero`, and use that `python`/`jupyter`.

Or regenerate the outputs without the notebook: `.venv\Scripts\python run_assignment.py`. Either way, everything is written to `artifacts/`.

Every caption and answer is computed from the numbers of the current run, so the text stays consistent with the graphs and tables even if the networks' results shift slightly between runs.
