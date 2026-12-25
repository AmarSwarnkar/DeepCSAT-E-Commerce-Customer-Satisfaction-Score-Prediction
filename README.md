# DeepCSAT: E-Commerce Customer Satisfaction Score Prediction

Local research dashboard for predicting customer satisfaction using the frozen
Experiment A neural network. It displays sampled tensor activations, layer
timings, class scores and the saved evaluation metrics.

## Run with Python

Use Python 3.11 and a new virtual environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe deployment/dashboard.py
```

Open http://127.0.0.1:8501 if the browser does not open automatically.
Edit the example inputs and select **Run prediction**. Press Ctrl+C to stop.

## Run with Docker

```powershell
docker build -t deepcsat-dashboard .
docker run --rm -p 8501:8501 deepcsat-dashboard
```

Open http://127.0.0.1:8501. A Docker hosting service can run the same image.
The application reads the hosting service's PORT environment variable when
provided and otherwise uses port 8501.

## Model and limitations

The frozen model uses 1,515 encoded inputs and hidden layers of 256, 128 and
64 units, with five output scores. The animation displays up to 12 sampled
values per layer. Timing is measured for one CPU inference pass and varies
between runs. Class scores are uncalibrated.

The final test accuracy was 56.32%, balanced accuracy 24.64%, and macro F1
23.63%. The always-CSAT-5 baseline achieved 71.92% accuracy on the same
holdout. This is a research demonstration and is unsuitable for unvalidated
individual decisions.

## Contents and data

The repository includes the frozen model and preprocessing artifact needed
for inference. The preprocessor may contain category names from training,
including agent names. Confirm permission to share these artifacts before
making the repository public. Raw customer datasets are intentionally excluded.
