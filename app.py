import streamlit as st
import numpy as np
import pickle

#Page Config
st.set_page_config(
    page_title="Wine Quality Lab",
    page_icon="🍷",
    layout="wide"
)

#Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f6e8ec, #fdf6f8);
}

.header {
    text-align: center;
    padding: 20px;
    font-size: 42px;
    font-weight: bold;
    color: #5a0f2e;
}

.subtext {
    text-align: center;
    font-size: 18px;
    color: #6b2b3e;
    margin-bottom: 30px;
}

.card {
    background-color: white;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

.predict-btn button {
    background: linear-gradient(90deg, #7b1e3c, #5a0f2e);
    color: white;
    font-size: 20px;
    height: 3.2em;
    width: 100%;
    border-radius: 14px;
}

.result {
    font-size: 26px;
    color: #5a0f2e;
    text-align: center;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

#Header
st.markdown("<div class='header'>🍷 Wine Quality Lab</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtext'>Analyze wine chemistry and predict quality like a sommelier</div>",
    unsafe_allow_html=True
)

st.image(
    "https://www.vinoandbeyond.com/wp-content/uploads/2025/03/t-ed-hOgog7l-iuY-unsplash_low-1024x683.jpg",
    use_container_width=True
)

#Load Model 
with open("model_RF.sav", "rb") as f:
    model = pickle.load(f)

try:
    with open("scaler_model.sav", "rb") as f:
        scaler = pickle.load(f)
except:
    scaler = None

#Sidebar Controls
st.sidebar.title("🧪 Wine Chemistry Panel")

fixed_acidity = st.sidebar.slider("Fixed Acidity", 3.0, 15.0, 7.4)
volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.1, 2.0, 0.7)
citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.0)
residual_sugar = st.sidebar.slider("Residual Sugar", 0.5, 15.0, 1.9)
chlorides = st.sidebar.slider("Chlorides", 0.01, 0.2, 0.076)
free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 1.0, 70.0, 11.0)
total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide", 6.0, 300.0, 34.0)
density = st.sidebar.slider("Density", 0.9900, 1.0050, 0.9978)
pH = st.sidebar.slider("pH", 2.5, 4.5, 3.51)
sulphates = st.sidebar.slider("Sulphates", 0.3, 2.0, 0.56)
alcohol = st.sidebar.slider("Alcohol (%)", 8.0, 15.0, 9.4)

#Main Content
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🔬 Wine Chemical Summary")

    st.write(f"""
    - **Acidity Balance:** {fixed_acidity + volatile_acidity:.2f}  
    - **Sweetness Level:** {residual_sugar}  
    - **Alcohol Strength:** {alcohol}%  
    - **Sulphates:** {sulphates}  
    """)

    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🍷 Quality Prediction")

    input_data = np.array([[
        fixed_acidity,
        volatile_acidity,
        citric_acid,
        residual_sugar,
        chlorides,
        free_sulfur_dioxide,
        total_sulfur_dioxide,
        density,
        pH,
        sulphates,
        alcohol
    ]])

    if scaler:
        input_data = scaler.transform(input_data)

    if st.button("🔮 Analyze Wine", key="predict"):
        prediction = model.predict(input_data)[0]
        st.markdown(
            f"<div class='result'>Predicted Wine Quality: {int(prediction)}</div>",
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)
