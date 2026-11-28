# GameBench AI — Gaming FPS Prediction & PC Analyzer

A student-customized Streamlit application for estimated gaming FPS prediction, comparing two PC configurations, and exploring the hardware specification tables bundled with the supplied model artifacts.

## Features
- Estimated average FPS prediction for supported CPUs, GPUs, games and resolutions.
- Side-by-side comparison of two PC configurations.
- Searchable CPU and GPU specification tables.
- Model coverage and limitations shown in the app.

## Run locally (Windows)
1. Install Python 3.11.
2. Open this folder in VS Code.
3. Open Terminal and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, use Command Prompt and run:
```bat
.venv\Scripts\activate.bat
```

## Important model and data limitations
The supplied ZIP contained:
- a trained Random Forest model (`assets/fps_model.pkl`);
- a game label encoder and model feature list;
- CPU and GPU lookup tables;
- two training/EDA notebooks.

It did **not** contain the raw `fps_benchmark.csv` dataset referenced by the training notebook. As a result, this version reuses the existing trained model and does not independently retrain it or reproduce its reported evaluation score. Treat FPS values as estimates, not guaranteed benchmark results.

The current model covers only the hardware and games present in the bundled lookup tables and encoder. It should not be described as a universal predictor. The resolution codes in the application follow the original notebook's mapping: 720p=1, 1080p=2, 1440p=3, 4K=4.

## Project structure
```text
GameBench_AI/
├── app.py
├── requirements.txt
├── README.md
├── NOTICE.md
├── assets/
│   ├── cpu_specs_lookup.csv
│   ├── gpu_specs_lookup.csv
│   ├── fps_model.pkl
│   ├── game_encoder.pkl
│   └── model_columns.pkl
└── notebooks/
    ├── 01_EDA_and_Research_reference.ipynb
    └── 02_Model_Training_reference.ipynb
```

## Academic integrity and attribution
This is an adapted project, not a claim of sole authorship of the inherited model, training notebooks, or lookup data. Review `NOTICE.md`, verify the source repository's license, and obtain permission where required before redistributing third-party code or artifacts. In your report, separate inherited components from your own implementation and experiments.

## Suggested next research step
Obtain the original benchmark CSV or select a clearly documented measured-FPS dataset. Then build and evaluate your own training pipeline with a train/test split, MAE, RMSE and R², and document data coverage and limitations.
