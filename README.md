# Chemical Properties and Red Wine Quality
Heba Ikhlayel · CSE 532 · Final project

## Setup and reproduce
Use Python 3.12. Extract this folder before running commands.
From a terminal in this folder:

    python -m pip install -r requirements.txt
    python analyze.py

On some systems use python3 instead of python. The script overwrites the generated
results files. Model fitting may take a few minutes. The run used Python 3.12.14.
No online services or credentials are needed to run the analysis.

Alternatively, install Jupyter (`python -m pip install notebook`) and open
Final_Wine_Quality.ipynb from this folder, then choose Run All. Its cells are
unexecuted in the supplied file; the saved CSV/JSON results are from the completed
script run. The notebook calls the same analyze.py implementation.

## Files
- analyze.py: full preprocessing, training, tuning, evaluation and bootstrap.
- winequality-red.csv: original semicolon-separated source file.
- results/results.json: full precision metrics, parameters, versions and file hash.
- results/model_comparison.csv: overall model comparison.
- results/errors_by_quality.csv: selected forest results by true score.
- results/held_out_predictions.csv: test row identifiers and predictions.
- results/summary_statistics.csv: original-data summary.
- figures/: publication-quality PDF plots and PNG previews.

The raw exploration uses 1,599 rows. Prediction uses 1,359 unique rows with an
80/20 stratified split (1,087 train / 272 test), seed 42. Five training folds select
tree parameters and the primary model by MAE. All models share the held-out set.
No copies of test rows are retained in the training-repeat sensitivity check.
The bootstrap describes fixed-test sample uncertainty, not refitting uncertainty.

## Main result
Random forest test MAE 0.486465; baseline MAE 0.692066. This is a 29.7% reduction
on this split. The forest advantage over linear regression is small and uncertain.
Rare scores have large errors. Results support association and prediction, not
causation. See the written report for limitations and numerical details.

## GitHub upload required by the course
1. Create a repository on GitHub named red-wine-quality-project (or your choice).
2. Use Add file > Upload files and upload the CONTENTS of this extracted folder.
3. Commit the files. Open the repository and confirm README.md is visible.
4. Copy its actual URL into your final submission with the report and recording.
   If it is private, provide the instructor access. No live URL is supplied here.

## Sources and data license
Cortez et al. (2009). Wine Quality. UCI Machine Learning Repository.
https://doi.org/10.24432/C56S3T
https://archive.ics.uci.edu/dataset/186/wine+quality
Dataset license: Creative Commons Attribution 4.0 (CC BY 4.0).
https://creativecommons.org/licenses/by/4.0/
Original study: Cortez et al. (2009), Modeling wine preferences by data mining
from physicochemical properties, Decision Support Systems 47(4), 547–553.
https://doi.org/10.1016/j.dss.2009.05.016
Methods: https://scikit-learn.org/stable/modules/model_evaluation.html

## Completed student notebook
Wine_Quality_Project.ipynb is the completed notebook used for the final project. Open it beside the CSV and choose Restart Kernel and Run All to reproduce the full sequence. It passed top-to-bottom execution on November 29, 2026. Its saved graph and result tables are included at the top level. The notebook viewed initial test errors before the training CV check, so the comparison is exploratory. Final_Wine_Quality.ipynb is an optional script-based entry point, not the completed student notebook.
