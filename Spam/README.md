# Spam Classification

This folder contains an SMS/email spam classification experiment, its notebook, source script, dataset, and serialized model artifacts.

## Run inference

Run the script from any working directory after installing the project's Python dependencies:

```bash
python Spam/spam.py
```

The script resolves `tfidf_vectorizer.pkl` and `spam_classifier_model.pkl` relative to its own file location, so it no longer depends on the shell's current working directory.

## Model artifact compatibility

The vectorizer and classifier are a matched pair. Use the same preprocessing and feature-engineering pipeline that was used during training. Do not replace one artifact independently. Only load pickle/joblib files from trusted sources because deserialization can execute code.

## Reproducibility gaps

- A project-specific dependency file is not yet provided.
- The training notebook contains a machine-specific absolute dataset path that must be replaced with a relative path before the notebook is reproducible on another machine.
- Add a held-out evaluation report and document class balance, precision, recall, F1-score, and confusion matrix before presenting model performance claims.
