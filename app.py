import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Student Dashboard",
    layout="wide"
)

# ==============================
# CSS DESIGN
# ==============================
st.markdown("""
<style>
.stApp{
    background: linear-gradient(to right,#141E30,#243B55);
    color:white;
}

h1,h2,h3{
    color:white !important;
}

[data-testid="stMetric"]{
    background: linear-gradient(135deg,#ff9966,#ff5e62);
    padding:20px;
    border-radius:15px;
    box-shadow:0px 4px 15px rgba(0,0,0,0.35);
}

section[data-testid="stSidebar"]{
    background: linear-gradient(#4A00E0,#8E2DE2);
}
</style>
""", unsafe_allow_html=True)

# ==============================
# LOAD DATA
# ==============================
data = pd.read_csv("StudentsPerformance.csv")

# ==============================
# ENCODING
# ==============================
encoders = {}

categorical_cols = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course"
]

for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

# ==============================
# MODEL
# ==============================
X = data.drop("math score", axis=1)
y = (data["math score"] > 50).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

# ==============================
# HEADER
# ==============================
st.title("🎓 Student Performance Dashboard")

# ==============================
# METRICS
# ==============================
c1,c2,c3 = st.columns(3)

c1.metric("📊 Accuracy", f"{accuracy:.2f}")
c2.metric("📚 Avg Reading", f"{data['reading score'].mean():.1f}")
c3.metric("✍ Avg Writing", f"{data['writing score'].mean():.1f}")

# ==============================
# SIDEBAR INPUT
# ==============================
st.sidebar.header("Enter Student Details")

gender = st.sidebar.selectbox("Gender", ["female","male"])

race = st.sidebar.selectbox(
    "Race",
    ["group A","group B","group C","group D","group E"]
)

parent_edu = st.sidebar.selectbox(
    "Parental Education",
    [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ]
)

lunch = st.sidebar.selectbox("Lunch", ["standard","free/reduced"])

test_prep = st.sidebar.selectbox("Test Prep", ["none","completed"])

reading_score = st.sidebar.slider("Reading Score",0,100)
writing_score = st.sidebar.slider("Writing Score",0,100)

# ==============================
# DEFAULT PROB (prevents error)
# ==============================
pass_prob = 0.5
fail_prob = 0.5

# ==============================
# PREDICTION BUTTON
# ==============================
if st.sidebar.button("Predict"):

    gender_val = encoders["gender"].transform([gender])[0]
    race_val = encoders["race/ethnicity"].transform([race])[0]
    parent_val = encoders["parental level of education"].transform([parent_edu])[0]
    lunch_val = encoders["lunch"].transform([lunch])[0]
    test_val = encoders["test preparation course"].transform([test_prep])[0]

    sample = np.array([[gender_val, race_val, parent_val,
                        lunch_val, test_val,
                        reading_score, writing_score]])

    prediction = model.predict(sample)
    prob = model.predict_proba(sample)[0]

    fail_prob = prob[0]
    pass_prob = prob[1]

    # RESULT
    if prediction[0] == 1:
        st.success("✅ Prediction: PASS")
    else:
        st.error("❌ Prediction: FAIL")

    st.write(f"📊 Confidence → PASS: {pass_prob:.2f} | FAIL: {fail_prob:.2f}")

    # ==============================
    # SCORE METRICS
    # ==============================
    a,b = st.columns(2)
    a.metric("Reading Score", reading_score)
    b.metric("Writing Score", writing_score)

    # ==============================
    # STUDENT POSITION GRAPH
    # ==============================
    colA,colB = st.columns(2)

    with colA:
        st.subheader("📍 Student Position")

        fig1 = plt.figure()

        plt.scatter(
            data["reading score"],
            data["writing score"],
            c=data["reading score"],
            cmap="rainbow",
            alpha=0.6
        )

        plt.scatter(
            reading_score,
            writing_score,
            color="red",
            marker="X",
            s=300
        )

        plt.xlabel("Reading")
        plt.ylabel("Writing")

        st.pyplot(fig1)

    # ==============================
    # STUDENT VS AVERAGE
    # ==============================
    with colB:
        st.subheader("📊 Student vs Average")

        avg_r = data["reading score"].mean()
        avg_w = data["writing score"].mean()

        fig2 = plt.figure()

        labels = ["Reading", "Writing"]
        x = np.arange(len(labels))

        plt.bar(x - 0.2,
                [reading_score, writing_score],
                width=0.4,
                label="Student")

        plt.bar(x + 0.2,
                [avg_r, avg_w],
                width=0.4,
                label="Average")

        plt.xticks(x, labels)
        plt.ylabel("Score")
        plt.legend()

        st.pyplot(fig2)

    # ==============================
    # ==============================
# 📊 PASS / FAIL GRAPH (SMALLER)
# ==============================
st.subheader("📊 Prediction Confidence (PASS vs FAIL)")

fig3 = plt.figure(figsize=(3.5, 3.5))  # 👈 SMALL SIZE FIX

labels = ["FAIL", "PASS"]
values = [fail_prob, pass_prob]
colors = ["red", "green"]

plt.pie(
    values,
    labels=labels,
    autopct="%1.1f%%",
    colors=colors,
    startangle=90,
    textprops={'fontsize': 8}  # smaller text
)

plt.title("Model Confidence", fontsize=10)

st.pyplot(fig3)
st.subheader("📊 PASS Probability")

st.progress(float(pass_prob))
st.write(f"PASS Confidence: {pass_prob:.2f}")
st.write(f"FAIL Confidence: {fail_prob:.2f}")

# ==============================
# DATA INSIGHTS
# ==============================
st.subheader("📊 Dataset Insights")

d1,d2 = st.columns(2)

with d1:
    fig4 = plt.figure()
    plt.hist(data["reading score"], bins=20, color="gold", edgecolor="black")
    plt.title("Reading Score Distribution")
    st.pyplot(fig4)

with d2:
    fig5 = plt.figure()
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
    st.pyplot(fig5)