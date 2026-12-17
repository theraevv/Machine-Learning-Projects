# Machine Learning Repository Audit

Audit scope: source files, notebook code cells, repository tree, and serialized artifact layout inspected on 2026-12-17. This is a static review; model training and runtime behavior were not executed.

## High-priority methodology findings

### 1. Spam classification — vocabulary leakage and inefficient feature materialization

File: `Spam/index.ipynb`

- The TF-IDF vectorizer is fitted on the full dataset before the train/test split.
- The feature-engineering section fits the vectorizer again on all rows before splitting the engineered table.
- The notebook materializes sparse TF-IDF matrices as dense pandas DataFrames, which can use substantially more memory than necessary.
- A machine-specific absolute CSV path has been replaced with a portable project-relative path in the accompanying hygiene PR.

Recommended correction:
- Split raw messages and labels first, using a stratified split.
- Put TF-IDF and the classifier in a scikit-learn Pipeline.
- Run GridSearchCV only on the training partition.
- Evaluate once on the untouched test partition.
- Keep sparse matrices sparse. If extra engineered features are retained, combine them using a ColumnTransformer/FeatureUnion-style pipeline.
- Save the fitted preprocessing and classifier together as one inference artifact.

### 2. Spam/Ham — cross-validation sees the future test fold

File: `Spam/SpamHam/index.ipynb`

- TF-IDF is fitted before splitting.
- GridSearchCV is run on the entire `tfidf_matrix` and all labels even though a train/test split already exists.
- The selected estimator is then evaluated against a test fold that participated in hyperparameter selection.

Recommended correction:
- Split raw text and labels first.
- Fit preprocessing/vectorization inside a Pipeline.
- Run GridSearchCV on training data only.
- Use the test set only for one final evaluation.
- Persist the fitted pipeline rather than only the classifier.

### 3. Sentiment analysis — vectorizer fitted before holdout split

File: `Sentiment Analysis/index.ipynb`

- TF-IDF is fitted on the complete cleaned text column before train/test splitting.
- The notebook then uses the transformed data for both model fitting and evaluation.

Recommended correction:
- Use a Pipeline containing TfidfVectorizer and LinearSVC.
- Split raw text and labels before fitting any learned preprocessing.
- Use stratification where class counts permit.
- Persist the label mapping and fitted pipeline together.
- Report per-class precision, recall, F1, and a confusion matrix in addition to accuracy.

### 4. Thesis TF-IDF chatbot — reported evaluation is in-sample

File: `Thesis/tf_idf_ipynb_0_5.ipynb`

- The RandomForest model is fitted on the full dataset.
- Predictions and metrics are then computed on that same dataset.
- The resulting accuracy, precision, recall, and F1 do not estimate generalization to unseen questions.

Recommended correction:
- Create a stratified holdout split before fitting TF-IDF.
- Fit the vectorizer on training questions only.
- Train on training labels and report metrics only on held-out questions.
- Prefer intent-level or paraphrase-aware splits where near-duplicate FAQ patterns could otherwise appear in both partitions.

### 5. Thesis neural chatbot — split is not used for model training

File: `Thesis/botbot_thesis_1_9.ipynb`

- A train/test split is created from raw `documentX` and `documentY`.
- The neural model is subsequently trained on the full encoded arrays `x` and `y`, not the split training arrays.
- The later evaluation reloads the FAQ JSON used for training, so it is not an independent external test set.

Recommended correction:
- Encode the examples once, then split the encoded feature matrix and one-hot labels together.
- Train only on the training partition.
- Use a validation partition for model selection and reserve the test partition for final reporting.
- Remove any claim of independent test performance until a genuinely unseen dataset is used.

## Medium-priority findings

### 6. Stock forecasting — define the prediction horizon

File: `Stock Extractor + Streamlit visual/model.ipynb`

- The XGBoost and RandomForest experiments use a chronological 80/20 split and fit their scalers on training data only, which is a good starting point.
- The target is same-day Close while features include same-day market fields such as Open, High, and Low. If the intended use is to forecast the close before the market closes, High and Low are not yet known; this is target-time leakage.
- The LSTM sequence dimensions and target alignment were corrected in a separate pull request, but the notebook still needs a full rerun.

Recommended correction:
- Explicitly define whether this is end-of-day estimation or next-session forecasting.
- For a true forecast, create lagged features and predict a future close (for example, next trading day).
- Use walk-forward validation or expanding-window evaluation.
- Compare against a naive baseline such as previous close.
- Re-run the corrected LSTM notebook and report MAE/RMSE on aligned dates.

### 7. Crop recommendation

File: `Crop Recomendation/index.ipynb`

- The notebook uses a train/test split and GridSearchCV on the training partition.
- This is structurally better than the leakage patterns identified above.
- Still document the dataset source/license, class distribution, baseline, and per-class metrics. Verify the split is stratified.

## Repository-wide hygiene and reproducibility

- A tracked Python bytecode file exists under `Sentiment Analysis/__pycache__/`. The new root `.gitignore` prevents future untracked cache files from being added, but does not remove files already tracked by Git.
- Several model/vectorizer artifacts are stored as pickle/joblib files. Keep each model paired with the exact preprocessing artifact and record Python, scikit-learn, and joblib versions.
- Dataset sources, licenses, collection dates, and data dictionaries are not consistently documented.
- Notebooks contain saved outputs and should be cleaned of stale outputs after material changes.
- Training code should be extracted into reproducible scripts with fixed seeds, explicit data paths, and an evaluation report.
- Avoid reporting metrics from notebooks until the entire workflow has been rerun from a clean kernel.

## Review status

Safe repository hygiene and inference-path fixes are proposed in pull requests. Methodology changes that require retraining, changing model artifacts, or reinterpreting performance are documented rather than silently applied.
