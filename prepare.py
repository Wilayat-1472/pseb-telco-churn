import pandas as pd
def prepare(path):
    x=pd.read_csv(path)
    x=x.drop_duplicates().copy()
    x['TotalCharges']=pd.to_numeric(x['TotalCharges'],errors='coerce')
    assert x.customerID.is_unique
    y=x.pop('Churn').map({'No':0,'Yes':1})
    x=x.drop(columns=['customerID'])
    assert y.notna().all()
    return x,y.astype(int)
