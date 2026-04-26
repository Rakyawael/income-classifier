import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load saved models
pipeline = joblib.load('income_pipeline.pkl')
le = joblib.load('label_encoder.pkl')
feature_columns = joblib.load('feature_columns.pkl')

st.title('💰 Income Classifier')
st.write('Predict whether a person earns more than $50K/year')

# ── Input fields ──────────────────────────────────────────────
age = st.slider('Age', 17, 90, 35)
education_num = st.slider('Education Level (1-16)', 1, 16, 10)
hours_per_week = st.slider('Hours per Week', 1, 99, 40)
capital_gain = st.number_input('Capital Gain', 0, 15024, 0)
capital_loss = st.number_input('Capital Loss', 0, 2001, 0)
fnlwgt = st.number_input('Final Weight', 10000, 1500000, 189000)

workclass = st.selectbox('Workclass', ['Private', 'Self-emp-not-inc', 
             'Self-emp-inc', 'Federal-gov', 'Local-gov', 'State-gov', 'Without-pay'])

marital_status = st.selectbox('Marital Status', ['Married-civ-spouse', 
                  'Divorced', 'Never-married', 'Separated', 'Widowed', 
                  'Married-spouse-absent', 'Married-AF-spouse'])

occupation = st.selectbox('Occupation', ['Tech-support', 'Craft-repair', 
              'Other-service', 'Sales', 'Exec-managerial', 'Prof-specialty',
              'Handlers-cleaners', 'Machine-op-inspct', 'Adm-clerical',
              'Farming-fishing', 'Transport-moving', 'Priv-house-serv',
              'Protective-serv', 'Armed-Forces'])

relationship = st.selectbox('Relationship', ['Wife', 'Own-child', 'Husband',
               'Not-in-family', 'Other-relative', 'Unmarried'])

race = st.selectbox('Race', ['White', 'Asian-Pac-Islander', 
        'Amer-Indian-Eskimo', 'Other', 'Black'])

sex = st.selectbox('Sex', ['Male', 'Female'])

# ── Feature Engineering (same as training) ────────────────────
capital_net = capital_gain - capital_loss
has_capital_gain = int(capital_gain > 0)
has_capital_loss = int(capital_loss > 0)
is_fulltime = int(hours_per_week >= 40)
is_native = 1  # default

# hours category
if hours_per_week <= 20:
    hours_category = 'part-time'
elif hours_per_week <= 40:
    hours_category = 'full-time'
elif hours_per_week <= 60:
    hours_category = 'overtime'
else:
    hours_category = 'extreme'

# age group
if age <= 25:
    age_group = 'young'
elif age <= 35:
    age_group = 'early-career'
elif age <= 50:
    age_group = 'mid-career'
elif age <= 65:
    age_group = 'senior'
else:
    age_group = 'elderly'

# ── Build input dataframe ─────────────────────────────────────
input_dict = {
    'age': age, 'fnlwgt': fnlwgt, 'education.num': education_num,
    'capital.gain': capital_gain, 'capital.loss': capital_loss,
    'hours.per.week': hours_per_week, 'capital.net': capital_net,
    'has.capital.gain': has_capital_gain, 'has.capital.loss': has_capital_loss,
    'is.fulltime': is_fulltime, 'is.native': is_native,
    'workclass': workclass, 'marital.status': marital_status,
    'occupation': occupation, 'relationship': relationship,
    'race': race, 'sex': sex,
    'hours.category': hours_category, 'age.group': age_group
}

input_df = pd.DataFrame([input_dict])

# One-hot encode
cat_cols = ['workclass', 'marital.status', 'occupation',
            'relationship', 'race', 'sex', 'hours.category', 'age.group']
input_df = pd.get_dummies(input_df, columns=cat_cols)
input_df = input_df.reindex(columns=feature_columns, fill_value=0)

# ── Predict ───────────────────────────────────────────────────
if st.button('🔮 Predict Income'):
    prediction = pipeline.predict(input_df)
    result = le.inverse_transform(prediction)[0]
    
    if result == '>50K':
        st.success(f'✅ Predicted Income: **{result}** 🎉')
    else:
        st.warning(f'📊 Predicted Income: **{result}**')