# Student Pass/Fail Predictor

## Coursewise project description

This project estimates whether a student will achieve at least 10 out of 20 in mathematics. It uses 395 records from the UCI Student Performance maths dataset. A scikit-learn Pipeline combines median imputation, standardization and logistic regression. GridSearchCV compares ten configurations using five-fold cross-validation on training data. We evaluate the selected model on a held-out 20% test set and export it for a browser demo.

## Windows PowerShell

Extract the ZIP first. Open PowerShell in the folder containing train.py. Tested with Python 3.12 and Python 3.13.15. Install dependencies once with internet access.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

From a fresh terminal in this folder, run these commands in order. Training regenerates all model and result files. Only load trusted joblib files.

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe predict_demo.py 11 9 4 0 4
.\.venv\Scripts\python.exe predict_demo.py 16 17 3 0 0
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open http://127.0.0.1:8000/ and click **Demo row**. Expect Fail with a pass score of 21.23%. Stop the server with Ctrl+C. Opening HTML directly can block JSON loading. For a quick offline browser demo with Python installed, just run the last command with python in place of the virtual environment executable.

On macOS or Linux use python3.12 -m venv .venv and substitute .venv/bin/python for the Windows executable.

## Files and outputs

- student-mat.csv contains semicolon-separated data. Source credit goes to P. Cortez and A. Silva (2008), [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance).
- train.py fits the Pipeline and exports pipeline.joblib and web/model.json from the same estimator. Keep the fitted coefficients unchanged.
- cv_results.csv contains ten parameter combinations and their fold scores. Blank class_weight means None. Test data stays outside model selection.
- test_predictions.csv contains 79 held-out rows with zero-based source indices. Labels are 0 for fail and 1 for pass.
- results.txt includes the confusion matrix and per-class metrics. verify.py checks saved predictions, parameter export and row counts. These consistency checks do not select a model.
- predict_demo.py reloads the complete Pipeline. Inputs in order are G1, G2, studytime, failures and absences. The web controls require all five values.
- web/index.html uses the exported scaler, coefficients and intercept to compute the logistic score locally. No API key or backend is needed.
- VIVA.md covers the sample questions. requirements.txt pins the tested numerical packages.

## Results and limitations

The best configuration used C=100 and balanced class weights. Mean CV accuracy was 92.08%. Test accuracy was 69/79 (87.34%) versus 53/79 (67.09%) for always predicting pass. The model detected 25 of 26 failing students and flagged 9 passing students incorrectly. Fail precision was 73.53% and fail recall was 96.15%.

G1 and G2 must already be available. The dataset does not establish the date when absence counts were recorded. Confirm timing before claiming an early-warning use case. Study time has a negative fitted coefficient conditional on the other inputs. This association does not establish that studying hurts performance. The small test set and class weighting limit interpretation of the scores as calibrated probabilities. Use for coursework only.

## Submission

Push the project folder contents to your group repository. Keep the original authorship and group contributions accurate. Publish only the web folder as a static site with index.html and model.json together. No build step is needed. Check the public demo row, then submit the description above and the actual repository and web links in Coursewise.
