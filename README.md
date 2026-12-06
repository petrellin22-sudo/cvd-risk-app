# CVD Risk Assessment Platform

Streamlit app: upload a patient risk CSV -> logistic regression scoring -> drift "Legit Check" -> auto-generated PDF report.

## Files
- `app.py` - the dashboard (drag-and-drop upload, status steps, "Analyze & Generate Report" button, drift charts, PDF download)
- `engine.py` - cleaning, baseline model, drift detection (PSI + KS), model decay check (AUC, calibration, likelihood-ratio test), verdict logic
- `report.py` - builds the PDF with ReportLab
- `data/heart_disease_baseline.csv` - the original Heart Disease data used to train the baseline model
- `sample_data/` - four test files (stable, data drift, model decay, messy)
- `make_test_files.py` - script that builds the sample test files

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
