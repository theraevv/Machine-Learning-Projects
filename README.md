# Machine Learning Projects

A collection of machine-learning and NLP experiments developed with Python, pandas, and scikit-learn. The repository contains notebooks, datasets, trained artifacts, and small application demos.

## Project index

| Project | What is included |
|---|---|
| Crop Recommendation | Dataset and exploratory/modeling notebook |
| Sentiment Analysis | Text datasets, preprocessing, notebooks, saved vectorizer/model, and app scripts |
| Spam Classification | Email/SMS spam datasets, notebooks, saved model artifacts, and a CLI script |
| Stock Extractor + Streamlit Visual | Streamlit dashboard and modeling notebook |
| Thesis | Student inquiry chatbot FAQ data and thesis/modeling notebooks |

## Getting started

Use a separate virtual environment for each project when dependency requirements differ.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the libraries required by the specific notebook or application. Dependencies are not yet centrally pinned, so inspect notebook imports and app scripts before installing packages.

Run a notebook from its project folder:

```bash
jupyter lab
```

Run the stock dashboard from its folder after installing Streamlit and its dependencies:

```bash
streamlit run app.py
```

## Repository structure

- `Crop Recomendation/` — crop recommendation dataset and notebook
- `Sentiment Analysis/` — sentiment analysis datasets, preprocessing, models, and app scripts
- `Spam/` — spam classification datasets, notebooks, and inference scripts
- `Stock Extractor + Streamlit visual/` — stock data dashboard and notebook
- `Thesis/` — FAQ data and chatbot-related notebooks

## Reproducibility and artifact notes

Some projects include serialized `.pkl` model/vectorizer files. Load only artifacts you created or otherwise trust; pickle/joblib deserialization can execute arbitrary code.

For each project, the next step is to add a project-specific README documenting:

1. Problem statement and intended user.
2. Dataset source, license, target variable, and data limitations.
3. Cleaning and preprocessing steps.
4. Train/validation/test split strategy and leakage prevention.
5. Baseline and final model, with justified metrics.
6. How to reproduce training and run inference.
7. Known limitations and example outputs.

Do not report accuracy or other performance metrics unless they are reproducible from the included evaluation workflow.

## Current limitations

- The repository does not yet have a root dependency file or a consistent project-level setup guide.
- Several notebooks and datasets are stored together without a documented data dictionary.
- Some generated Python cache files and model artifacts are tracked.
- App scripts and notebook code need a cleanup pass before they can be presented as production-ready projects.

## Roadmap

- Add project-specific READMEs and pinned requirements.
- Remove generated cache files from version control.
- Add reusable training/evaluation scripts and tests.
- Add clear model cards and dataset citations.
- Separate raw data, processed data, source code, and model artifacts consistently.
