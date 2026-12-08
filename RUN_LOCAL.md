# Running the assignment solution locally

Keep `data/`, `external.parquet`, `make_vectors.py` and `check_tables.py` in this folder. The model uses Python 3.12 with NumPy and PyArrow; the supplied table checker also uses pandas. If these packages are not already installed, install them once:

```bash
python3 -m pip install -r requirements.txt
```

Generate and check both tables without internet access:

```bash
python3 make_vectors.py
python3 check_tables.py stocks.csv managers.csv
```

Reproduce the date-supported historical development checks:

```bash
python3 validate_model.py
python3 validate_ipo_rolling.py
python3 validate_forward_selection.py
OPENBLAS_NUM_THREADS=1 python3 compare_model_variants.py
```

For a simulated date, the checks blank a company name unless its model-used words occur in order in a selected SEC excerpt available by that date. This applies to training and target companies; missing support does not prove the name was nonpublic. The checks round simulated vectors to CSV precision, recompute cosine, and use exact ties. The forward selection script also verifies that removing reports and holdings filed after its selection date does not alter the selected setting. `MODEL_COMPARISON.md` describes the checks, their limitations, and why the original tables were retained.

`external.parquet` contains dated SEC excerpts and source URLs. Before submitting to Moodle, replace the first two placeholder lines of `answers.md` with the GitHub repository link and pushed commit hash. Consult `SUBMISSION.md` for what belongs on GitHub and Moodle.

Additional external-period 2024 and 2023 checks are documented in the local `historical_2024/REPORT.md` and `historical_2024/independent_2023/REPORT.md`. These reports, scripts and extra downloaded data are excluded from Git under the submission rules; `MODEL_COMPARISON.md` summarizes their results and limitations.
