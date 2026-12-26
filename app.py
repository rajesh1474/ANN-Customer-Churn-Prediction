import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle

# ---------------------------------------
# Load trained ANN model
# ---------------------------------------

model = tf.keras.models.load_model('model.h5')

# Load Gender Label Encoder
with open('label_encoder_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

# Load StandardScaler
with open('Scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Load Geography OneHotEncoder
with open('one_hot_encoder_geo.pkl', 'rb') as file:
    one_hot_encoder_geo = pickle.load(file)


# ---------------------------------------
# Streamlit App Title
# ---------------------------------------

st.title('Customer Churn Prediction')

st.write('Enter customer details to predict whether the customer will churn.')


# ---------------------------------------
# User Inputs
# ---------------------------------------

geography = st.selectbox(
    'Geography',
    one_hot_encoder_geo.categories_[0]
)

gender = st.selectbox(
    'Gender',
    label_encoder_gender.classes_
)

age = st.slider(
    'Age',
    min_value=18,
    max_value=92,
    value=30
)

balance = st.number_input(
    'Balance',
    min_value=0.0,
    value=0.0
)

credit_score = st.number_input(
    'Credit Score',
    min_value=300,
    max_value=900,
    value=650
)

estimated_salary = st.number_input(
    'Estimated Salary',
    min_value=0.0,
    value=50000.0
)

tenure = st.slider(
    'Tenure',
    min_value=0,
    max_value=10,
    value=5
)

num_of_products = st.slider(
    'Number of Products',
    min_value=1,
    max_value=4,
    value=1
)

has_cr_card = st.selectbox(
    'Has Credit Card',
    [0, 1]
)

is_active_member = st.selectbox(
    'Is Active Member',
    [0, 1]
)


# ---------------------------------------
# Prepare Input Data
# ---------------------------------------

input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})


# ---------------------------------------
# One Hot Encode Geography
# ---------------------------------------

geo_input = pd.DataFrame({
    'Geography': [geography]
})

geo_encoded = one_hot_encoder_geo.transform(geo_input)

# Handle sparse or dense encoder output
if hasattr(geo_encoded, 'toarray'):
    geo_encoded = geo_encoded.toarray()

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=one_hot_encoder_geo.get_feature_names_out(['Geography'])
)


# ---------------------------------------
# Combine Encoded Geography
# ---------------------------------------

input_data = pd.concat(
    [
        input_data.reset_index(drop=True),
        geo_encoded_df.reset_index(drop=True)
    ],
    axis=1
)


# ---------------------------------------
# Arrange Columns in Training Order
# ---------------------------------------

expected_columns = scaler.feature_names_in_

# Check missing columns
missing_columns = [
    col for col in expected_columns
    if col not in input_data.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.stop()

# Arrange columns
input_data = input_data[expected_columns]


# ---------------------------------------
# Scale Input Data
# ---------------------------------------

input_data_scaled = scaler.transform(input_data)


# ---------------------------------------
# Predict Customer Churn
# ---------------------------------------

if st.button('Predict Churn'):

    prediction = model.predict(
        input_data_scaled,
        verbose=0
    )

    prediction_proba = float(prediction[0][0])

    st.subheader('Prediction Result')

    if prediction_proba > 0.5:

        st.error(
            'The customer is likely to churn.'
        )

    else:

        st.success(
            'The customer is not likely to churn.'
        )

    st.write(
        f'Churn Probability: {prediction_proba:.2%}'
    )


# ---------------------------------------
# Display Input Data
# ---------------------------------------

with st.expander('View Processed Input Data'):
    st.dataframe(input_data)