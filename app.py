from pathlib import Path
import joblib, pandas as pd, streamlit as st
from prepare import prepare
st.set_page_config(page_title='Telco Churn Predictor')
st.title('Telco Churn Predictor')
here=Path(__file__).parent
X,_=prepare(here/'Telco-Customer-Churn.csv')
bundle=joblib.load(here/'churn.joblib')
st.caption('Historical model score; for supportive outreach prioritization, not an adverse decision.')
with st.form('customer'):
    a,b=st.columns(2); fields={}
    for i,c in enumerate(bundle['features']):
        container=[a,b][i%2]
        if c in ['tenure','MonthlyCharges','TotalCharges']:
            fields[c]=container.number_input(c,min_value=0.0,value=float(X[c].median()))
        else:
            vals=sorted(X[c].dropna().unique().tolist())
            fields[c]=container.selectbox(c,vals)
    run=st.form_submit_button('Estimate churn risk')
if run:
    prob=float(bundle['estimator'].predict_proba(pd.DataFrame([fields],columns=bundle['features']))[0,1])
    st.metric('Estimated churn probability',f'{prob:.1%}')
    st.write('Review for supportive outreach' if prob>=bundle['threshold'] else 'Below the outreach threshold')
