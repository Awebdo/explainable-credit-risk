# Credit Risk Decision Support

## Files
- credit_risk_project.ipynb: analysis, training, evaluation, explanations, drift
- app.py: Streamlit app
- credit_model.pkl, requirements.txt: created by the notebook
- model_card.md

## Run
1. Open the notebook in Google Colab and choose Runtime > Run all.
2. Download credit_model.pkl and requirements.txt from the Colab files panel.
3. Put them in one folder with app.py and open it in PyCharm (use the same Python version as Colab).
4. In the terminal: `pip install -r requirements.txt` then `streamlit run app.py`

The app writes audit_log.csv in the same folder.

## Data
UCI Statlog (German Credit Data), UCI Machine Learning Repository.
Libraries: scikit-learn, SHAP, pandas, NumPy, SciPy, matplotlib, seaborn, Streamlit.
