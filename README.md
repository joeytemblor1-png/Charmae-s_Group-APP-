# Birth Patterns Analytics

Run:  `pip install -r requirements.txt` then `python -m streamlit run app.py`

Files
- app.py / analysis.py : the dashboard and its data + model code (same structure as the underemployment app)
- raw_births_cleaned.csv : parsed from the PSA table (as published; includes national total and Foreign Country)
- ml_dataset.csv : parsed from the structured "Mapping Birth Patterns" PDF (regions only)
- prepare_data.py : rebuilds both CSVs from the PDFs: `python prepare_data.py <PSA.pdf> <Mapping.pdf>`
