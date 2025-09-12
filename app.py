import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import base64

# Set page configuration
st.set_page_config(page_title="IBM HR Attrition Predictor", layout="wide")

# Custom CSS styling
st.markdown("""
<style>
    .main {background-color: #f5f5f5;}
    .stApp {max-width: 1200px; margin: 0 auto;}
    h1 {color: #0f62fe; text-align: center; margin-bottom: 20px;}
    h2 {color: #393939; margin-top: 20px; margin-bottom: 10px;}
    .stButton>button {background-color: #0f62fe; color: white; font-weight: bold; border-radius: 5px;}
    .stButton>button:hover {background-color: #0353e9;}
    .prediction-box {padding: 20px; border-radius: 10px; margin-top: 20px;}
    .stay-box {background-color: #defbe6; border: 1px solid #24a148;}
    .leave-box {background-color: #fff1f1; border: 1px solid #fa4d56;}
    .sidebar .sidebar-content {background-color: #ffffff;}
    .stSlider>div>div>div {background-color: #0f62fe;}
    .css-1kyxreq {justify-content: center;}
</style>
""", unsafe_allow_html=True)

# Load the model
model = joblib.load("xgb_model.pkl")

# IBM logo and header
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    # Display IBM logo
    with open("ibm_logo.svg", "r") as f:
        svg = f.read()
    st.markdown(f"<div style='text-align: center; margin-bottom: 10px;'>{svg}</div>", unsafe_allow_html=True)
    
    st.title("HR Attrition Predictor")
    st.markdown("<p style='text-align: center; color: #525252; margin-bottom: 30px;'>Fill in the employee details to predict if the employee is likely to leave.</p>", unsafe_allow_html=True)

# Create tabs for input and results
tab1, tab2 = st.tabs(["📋 Employee Information", "📊 Prediction Results"])

with tab1:
    # Organize input fields into logical sections with columns for better layout
    st.markdown("### 📌 Personal Information")
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 18, 60, 30)
        gender = st.selectbox("Gender", ['Male', 'Female'])
        marital_status = st.selectbox("Marital Status", ['Single', 'Married', 'Divorced'])
        distance_from_home = st.slider("Distance From Home (km)", 1, 30, 10)
    
    with col2:
        education = st.slider("Education Level (1-5)", 1, 5, 3, help="1=Below College, 2=College, 3=Bachelor, 4=Master, 5=Doctor")
        education_field = st.selectbox("Education Field", ['Life Sciences', 'Other', 'Medical', 'Marketing', 'Technical Degree', 'Human Resources'])
        num_companies = st.slider("Number of Companies Worked", 0, 10, 2)
        total_working_years = st.slider("Total Working Years", 0, 40, 5)
    
    st.markdown("### 💼 Job Information")
    col1, col2 = st.columns(2)
    
    with col1:
        department = st.selectbox("Department", ['Sales', 'Research & Development', 'Human Resources'])
        job_role = st.selectbox("Job Role", ['Sales Executive', 'Research Scientist', 'Laboratory Technician', 'Manufacturing Director', 'Healthcare Representative', 'Manager', 'Sales Representative', 'Research Director', 'Human Resources'])
        job_level = st.slider("Job Level", 1, 5, 2)
        business_travel = st.selectbox("Business Travel", ['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'])
        overtime = st.selectbox("OverTime", ['Yes', 'No'])
    
    with col2:
        years_at_company = st.slider("Years At Company", 0, 40, 5)
        years_in_current_role = st.slider("Years In Current Role", 0, 18, 2)
        years_since_last_promo = st.slider("Years Since Last Promotion", 0, 15, 1)
        years_with_manager = st.slider("Years With Current Manager", 0, 17, 3)
        training_times = st.slider("Training Times Last Year", 0, 6, 2)
    
    st.markdown("### 💰 Compensation")
    col1, col2 = st.columns(2)
    
    with col1:
        monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000)
        daily_rate = st.number_input("Daily Rate", 100, 1500, 500)
        hourly_rate = st.number_input("Hourly Rate", 30, 100, 50)
    
    with col2:
        monthly_rate = st.number_input("Monthly Rate", 1000, 20000, 10000)
        percent_salary_hike = st.slider("Percent Salary Hike", 10, 25, 15)
        stock_option = st.slider("Stock Option Level", 0, 3, 1)
    
    st.markdown("### 😊 Satisfaction Metrics")
    col1, col2 = st.columns(2)
    
    with col1:
        job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3, help="1=Low, 2=Medium, 3=High, 4=Very High")
        env_satisfaction = st.slider("Environment Satisfaction (1-4)", 1, 4, 3, help="1=Low, 2=Medium, 3=High, 4=Very High")
    
    with col2:
        job_involvement = st.slider("Job Involvement (1-4)", 1, 4, 3, help="1=Low, 2=Medium, 3=High, 4=Very High")
        relationship_satisfaction = st.slider("Relationship Satisfaction (1-4)", 1, 4, 3, help="1=Low, 2=Medium, 3=High, 4=Very High")
        work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 3, help="1=Bad, 2=Good, 3=Better, 4=Best")
        performance_rating = st.slider("Performance Rating (1-4)", 1, 4, 3, help="1=Low, 2=Good, 3=Excellent, 4=Outstanding")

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

# Prediction button with enhanced styling
predict_col1, predict_col2, predict_col3 = st.columns([1, 2, 1])
with predict_col2:
    predict_button = st.button("Predict Attrition", use_container_width=True)

# Switch to the results tab when prediction is made
if predict_button:
    # Switch to the results tab
    tab2.active = True
    
    with tab2:
        # Make prediction
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        stay_probability = prediction_proba[0] * 100
        leave_probability = prediction_proba[1] * 100
        
        # Display prediction result with enhanced styling
        if prediction == 1:
            st.markdown(f"""
            <div class='prediction-box leave-box'>
                <h2 style='color: #da1e28; text-align: center;'>❌ The employee is likely to leave</h2>
                <p style='text-align: center; font-size: 18px;'>Probability of leaving: {leave_probability:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class='prediction-box stay-box'>
                <h2 style='color: #198038; text-align: center;'>✅ The employee is likely to stay</h2>
                <p style='text-align: center; font-size: 18px;'>Probability of staying: {stay_probability:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Add visualization for prediction probabilities
        st.markdown("### Prediction Probability")
        fig, ax = plt.subplots(figsize=(10, 2))
        
        # Create a horizontal bar chart for probabilities
        labels = ['Stay', 'Leave']
        probabilities = [stay_probability, leave_probability]
        colors = ['#24a148', '#fa4d56']
        
        ax.barh(labels, probabilities, color=colors)
        ax.set_xlim(0, 100)
        ax.set_xlabel('Probability (%)')
        ax.grid(axis='x', linestyle='--', alpha=0.7)
        
        for i, v in enumerate(probabilities):
            ax.text(v + 1, i, f"{v:.1f}%", va='center')
        
        st.pyplot(fig)
        
        # Display key factors that might be influencing the prediction
        st.markdown("### Key Factors to Consider")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔴 Risk Factors")
            if overtime == 'Yes':
                st.markdown("- Employee is working overtime")
            if distance_from_home > 15:
                st.markdown("- Long distance from home")
            if job_satisfaction < 3:
                st.markdown("- Low job satisfaction")
            if years_since_last_promo > 5:
                st.markdown("- Long time since last promotion")
        
        with col2:
            st.markdown("#### 🟢 Positive Factors")
            if job_satisfaction > 3:
                st.markdown("- High job satisfaction")
            if work_life_balance > 3:
                st.markdown("- Good work-life balance")
            if years_with_manager > 5:
                st.markdown("- Long-term relationship with manager")
            if job_involvement > 3:
                st.markdown("- High job involvement")
