# IBM HR Attrition Predictor

A Streamlit web application that predicts employee attrition using machine learning. This application uses an XGBoost model trained on IBM HR Analytics Employee Attrition & Performance dataset.

## Features

- Interactive UI for inputting employee attributes
- Real-time prediction of attrition probability
- Data visualization of prediction results
- Professional styling with IBM color palette
- Responsive layout for different screen sizes

## Dependencies

This application requires the following Python packages:

- streamlit
- pandas
- numpy
- joblib
- matplotlib
- seaborn
- pillow
- xgboost
- scikit-learn

All dependencies are listed in the `requirements.txt` file.

## Local Development

1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application: `streamlit run app.py`

## Deployment on Streamlit Cloud

### Prerequisites

1. A GitHub account
2. Your code pushed to a GitHub repository

### Deployment Steps

1. **Create a GitHub repository**
   - Create a new repository on GitHub
   - Push your code to the repository including:
     - app.py
     - requirements.txt
     - xgb_model.pkl
     - ibm_logo.svg
     - README.md

2. **Sign up for Streamlit Cloud**
   - Go to [Streamlit Cloud](https://streamlit.io/cloud)
   - Sign in with your GitHub account

3. **Deploy your app**
   - Click "New app"
   - Select your repository, branch, and main file path (app.py)
   - Click "Deploy"

4. **Advanced Settings (Optional)**
   - You can customize your app's URL
   - Set up authentication if needed
   - Configure resource limits

5. **Monitoring and Updates**
   - Your app will automatically update when you push changes to your GitHub repository
   - You can view logs and metrics in the Streamlit Cloud dashboard

## Model Information

The prediction model is an XGBoost classifier trained on IBM HR Analytics data. The model is saved as `xgb_model.pkl` and loaded using joblib.

## License

This project is licensed under the MIT License - see the LICENSE file for details.