import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the model
model = joblib.load("xgb_model.pkl")

st.title("IBM HR Employee Attrition Predictor")
st.write("Fill in the employee details to predict if the employee is likely to leave.")

# Input fields
age = st.slider("Age", 18, 60, 30)
business_travel = st.selectbox("Business Travel", ['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'])
daily_rate = st.number_input("Daily Rate", 100, 1500, 500)
department = st.selectbox("Department", ['Sales', 'Research & Development', 'Human Resources'])
distance_from_home = st.slider("Distance From Home (km)", 1, 30, 10)
education = st.slider("Education Level (1-5)", 1, 5, 3)
education_field = st.selectbox("Education Field", ['Life Sciences', 'Other', 'Medical', 'Marketing', 'Technical Degree', 'Human Resources'])
env_satisfaction = st.slider("Environment Satisfaction (1-4)", 1, 4, 3)
gender = st.selectbox("Gender", ['Male', 'Female'])
hourly_rate = st.number_input("Hourly Rate", 30, 100, 50)
job_involvement = st.slider("Job Involvement (1-4)", 1, 4, 3)
job_level = st.slider("Job Level", 1, 5, 2)
job_role = st.selectbox("Job Role", ['Sales Executive', 'Research Scientist', 'Laboratory Technician', 'Manufacturing Director', 'Healthcare Representative', 'Manager', 'Sales Representative', 'Research Director', 'Human Resources'])
job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
marital_status = st.selectbox("Marital Status", ['Single', 'Married', 'Divorced'])
monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000)
monthly_rate = st.number_input("Monthly Rate", 1000, 20000, 10000)
num_companies = st.slider("Number of Companies Worked", 0, 10, 2)
overtime = st.selectbox("OverTime", ['Yes', 'No'])
percent_salary_hike = st.slider("Percent Salary Hike", 10, 25, 15)
performance_rating = st.slider("Performance Rating (1-4)", 1, 4, 3)
relationship_satisfaction = st.slider("Relationship Satisfaction (1-4)", 1, 4, 3)
stock_option = st.slider("Stock Option Level", 0, 3, 1)
total_working_years = st.slider("Total Working Years", 0, 40, 5)
training_times = st.slider("Training Times Last Year", 0, 6, 2)
work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 3)
years_at_company = st.slider("Years At Company", 0, 40, 5)
years_in_current_role = st.slider("Years In Current Role", 0, 18, 2)
years_since_last_promo = st.slider("Years Since Last Promotion", 0, 15, 1)
years_with_manager = st.slider("Years With Current Manager", 0, 17, 3)

# Encode categorical variables
business_travel_map = {'Travel_Rarely': 1, 'Travel_Frequently': 2, 'Non-Travel': 0}
education_field_map = {'Life Sciences': 1, 'Other': 5, 'Medical': 2, 'Marketing': 3, 'Technical Degree': 4, 'Human Resources': 0}
gender_map = {'Male': 1, 'Female': 0}
department_map = {'Sales': 2, 'Research & Development': 1, 'Human Resources': 0}
job_role_map = {
    'Sales Executive': 7, 'Research Scientist': 6, 'Laboratory Technician': 3,
    'Manufacturing Director': 2, 'Healthcare Representative': 1, 'Manager': 4,
    'Sales Representative': 8, 'Research Director': 5, 'Human Resources': 0
}
marital_status_map = {'Single': 2, 'Married': 1, 'Divorced': 0}
overtime_map = {'Yes': 1, 'No': 0}

input_data = pd.DataFrame({
    'Age': [age],
    'BusinessTravel': [business_travel_map[business_travel]],
    'DailyRate': [daily_rate],
    'Department': [department_map[department]],
    'DistanceFromHome': [distance_from_home],
    'Education': [education],
    'EducationField': [education_field_map[education_field]],
    'EnvironmentSatisfaction': [env_satisfaction],
    'Gender': [gender_map[gender]],
    'HourlyRate': [hourly_rate],
    'JobInvolvement': [job_involvement],
    'JobLevel': [job_level],
    'JobRole': [job_role_map[job_role]],
    'JobSatisfaction': [job_satisfaction],
    'MaritalStatus': [marital_status_map[marital_status]],
    'MonthlyIncome': [monthly_income],
    'MonthlyRate': [monthly_rate],
    'NumCompaniesWorked': [num_companies],
    'OverTime': [overtime_map[overtime]],
    'PercentSalaryHike': [percent_salary_hike],
    'PerformanceRating': [performance_rating],
    'RelationshipSatisfaction': [relationship_satisfaction],
    'StockOptionLevel': [stock_option],
    'TotalWorkingYears': [total_working_years],
    'TrainingTimesLastYear': [training_times],
    'WorkLifeBalance': [work_life_balance],
    'YearsAtCompany': [years_at_company],
    'YearsInCurrentRole': [years_in_current_role],
    'YearsSinceLastPromotion': [years_since_last_promo],
    'YearsWithCurrManager': [years_with_manager]
})

# Prediction
if st.button("Predict Attrition"):
    prediction = model.predict(input_data)[0]
    if prediction == 1:
        st.error("❌ The employee is likely to leave.")
    else:
        st.success("✅ The employee is likely to stay.")
