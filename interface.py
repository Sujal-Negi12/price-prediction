import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import streamlit as st
import matplotlib.pyplot as plt

df = pd.read_csv(r'C:\Users\HP\Desktop\sujal singh negi\Dynamic_Dataset.csv')
print("Dataset Loaded:", df.shape)
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)
n = len(df)
df['Price'] = (df['Competitor_Price'] * 0.95 + 
               df['Demand'] * 0.5 - 
               df['Stock'] * 0.1 + 
               df['Customer_Rating'] * 50 - 
               df['Discount'] * 10 + 
               np.where(df['Season']=='Festival', 200, 0) + 
               np.random.normal(0, 50, n))

le_season = LabelEncoder()
le_day = LabelEncoder()

df['Season'] = le_season.fit_transform(df['Season'])
df['Day_Time'] = le_day.fit_transform(df['Day_Time'])

X = df.drop('Price', axis=1)
y = df['Price']
 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Dataset Loaded:", df.shape)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("R2 Score:", r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
# feature_importances = pd.Series(model.feature_importances_, index=X.columns)
# feature_importances.nlargest(8).plot(kind='barh')
# plt.title('Feature Importance for Price Prediction')
# plt.tight_layout()
# plt.savefig('feature_importance.png') 
# print("Graph saved: feature_importance.png")
# plt.figure(figsize=(6,4))
# plt.scatter(y_test, y_pred, alpha=0.5)
# plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--') # perfect line
# plt.xlabel('Actual Price')
# plt.ylabel('Predicted Price')
# plt.title('Actual vs Predicted Price')
# plt.savefig('pred_vs_actual.png')
# print("Graph saved: pred_vs_actual.png")
joblib.dump(model, 'pricing_model.pkl')
joblib.dump(le_season, 'le_season.pkl') 
joblib.dump(le_day, 'le_day.pkl')

# print("Model training")
import pandas as pd
import joblib
import streamlit as st
model = joblib.load('pricing_model.pkl')
le_season = joblib.load('le_season.pkl')
le_day = joblib.load('le_day.pkl')
import streamlit as st
st.markdown("<h1 class='title-glow'>📊 DYNAMIC PRICE SYSTEM 🚀</h1>", unsafe_allow_html=True)
st.markdown("<h3>PRICE PREDICTION</h3>", unsafe_allow_html=True)
st.markdown("---")
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0D47A1 0%, #1976D2 50%, #42A5F5 100%);
    min-height: 100vh;
}
[data-testid="stAppViewContainer"] > .main {
    background: transparent;
}
header, #MainMenu, footer {visibility: hidden;}
/* TITLE */
.title-glow {
    color: white !important;
    font-size: 40px !important;
    font-weight: 800;
    text-align: center;
    text-shadow: 0px 5px 15px rgba(0,0,0,1);
}
h3 {
    color: white !important;
    text-align: center;
    text-shadow: 0px 4px 12px rgba(0,0,0,0.9);
}
/* 1. LABEL*/
label, .stSelectbox label, .stNumberInput label, .stSlider label {
    color: white !important; 
    font-weight: 800;        
    font-size: 19px !important; 
    text-shadow: 0px 2px 8px rgba(0,0,0,0.9), 0px 0px 15px rgba(0,0,0,0.7);
    margin-bottom: 8px;       
    letter-spacing: 0.5px;  
}
/* 2. Input */
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
    background-color: white;
    color: #0D47A1;
    border-radius: 10px;
    border: 2px solid white;
    font-weight: 600;
    font-size: 17px !important;
    padding: 10px !important;
    box-shadow: 0 0 10px rgba(0,0,0,0.3);
}
/* 3. Slider */
.stSlider > div > div > div {
    background: #FF5252 !important;
}
/* 4. BUTTON */
.stButton>button {
    background: linear-gradient(90deg, #0D47A1, #01579B);
    color: white;
    font-size: 20px !important; 
    font-weight: bold;
    padding: 16px 30px;
    border-radius: 15px;
    border: none;
    width: 300px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.5);
    text-shadow: 0px 2px 5px rgba(0,0,0,0.8);
}
.stButton>button:hover {
    transform: scale(1.05);
    box-shadow: 0 6px 25px rgba(0,0,0,0.7);
}
/* 5. RESULT BOX */
.result-box {
    background: rgba(225, 245, 254, 0.2);
    padding: 25px;
    border-radius: 20px;
    border: 3px solid #E1F5FE;
    text-align: center;
    margin-top: 20px;
    backdrop-filter: blur(15px);
    box-shadow: 0 0 40px rgba(225, 245, 254, 0.8);
}
.result-title {
    color: white;
    font-size: 26px;
    font-weight: 700;
    text-shadow: 0 0 15px #E1F5FE;
}
.result-price {
    color: #E1F5FE;
    font-size: 56px; 
    font-weight: 900;
    text-shadow: 0 0 20px #E1F5FE;
}
</style>
""", unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    Demand = st.number_input("Demand", min_value=0, value=50)
    Stock = st.number_input("Stock", min_value=0, value=20)
    Competitor_Price = st.number_input("Competitor Price ₹", min_value=0.0, value=100.00, format="%.2f")
    Season = st.selectbox("Season", ["Summer", "Winter", "Monsoon", "Festival"])

with col2:
    Day_Time = st.selectbox("Day Time", ["Morning", "Afternoon", "Evening", "Night"])
    Customer_Rating = st.slider("Customer Rating", 1.0, 5.0, 4.0, 0.1)
    Discount = st.number_input("Discount %", min_value=0, max_value=100, value=10)
    Historical_Sales = st.number_input("Historical Sales", min_value=0, value=200)
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 Predict Best Price"):

    season_encoded = le_season.transform([Season])[0]
    day_encoded = le_day.transform([Day_Time])[0]

    input_data = [[Demand, Stock, Competitor_Price, season_encoded, day_encoded,
                   Customer_Rating, Discount, Historical_Sales]]

    predicted_price = model.predict(input_data)[0]

    final_price = predicted_price * (1 - Discount/100)
    st.markdown(f"""
    <div style='
        background: linear-gradient(135deg, rgba(0, 191, 255, 0.25), rgba(30, 144, 255, 0.25));
        border: 2px solid rgba(255, 255, 255, 0.8);
        border-radius: 20px;
        padding: 35px;
        text-align: center;
        color: white;
        box-shadow: 0 0 25px rgba(0, 191, 255, 0.8), 0 0 50px rgba(0, 191, 255, 0.4);
        backdrop-filter: blur(10px);
        margin-top: 20px;
    '>
        <div style='font-size: 20px; font-weight: 600; margin-bottom: 10px; opacity: 0.9;'>🎯 Predicted Price </div>
        <div style='font-size: 52px; font-weight: bold; text-shadow: 0 0 15px white;'>₹{final_price:.2f}</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.balloons()