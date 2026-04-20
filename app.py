"""
====================================================
Heart Disease Prediction - Streamlit Web App
Run with: streamlit run app.py
====================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc)

# ── Page Config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="🫀",
    layout="wide"
)

# ── Load & Prepare Data ──────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("heart.csv")
    cols = ['age','sex','cp','trestbps','chol','fbs','restecg',
            'thalach','exang','oldpeak','slope','ca','thal','target']
    if len(df.columns) == 14:
        df.columns = cols
    return df

@st.cache_resource
def train_models(df):
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree"      : DecisionTreeClassifier(random_state=42),
        "SVM"                : SVC(probability=True, random_state=42),
        "KNN"                : KNeighborsClassifier(n_neighbors=5),
        "Random Forest"      : RandomForestClassifier(n_estimators=100, random_state=42),
    }
    for m in models.values():
        m.fit(X_train_sc, y_train)

    return models, scaler, X_test_sc, y_test, X.columns.tolist()

df = load_data()
models, scaler, X_test_sc, y_test, feature_names = train_models(df)

# ── Sidebar Navigation ───────────────────────────────────────────
st.sidebar.title("🫀 Heart Disease App")
st.sidebar.markdown("---")
page = st.sidebar.radio("Go to", [
    "🏠 Home",
    "🔍 Predict",
    "📊 Model Results",
    "📈 Graphs",
    "📋 Dataset Info"
])

# ════════════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("🫀 Heart Disease Prediction System")
    st.markdown("### Machine Learning Mini Project")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records",    f"{len(df)}")
    col2.metric("Features",         "13")
    col3.metric("Disease Cases",    f"{df['target'].sum()}")
    col4.metric("Healthy Cases",    f"{(df['target']==0).sum()}")

    st.markdown("---")
    st.markdown("""
    ### About this Project
    This web application predicts whether a patient has **heart disease**
    based on 13 clinical features using 5 Machine Learning models.

    **Models used:**
    - Logistic Regression
    - Decision Tree
    - Support Vector Machine (SVM)
    - K-Nearest Neighbors (KNN)
    - Random Forest ⭐ (Best Model — 100% Accuracy)

    **Dataset:** Cleveland Heart Disease Dataset (Kaggle)
    """)

    st.markdown("---")
    st.markdown("### Target Distribution")
    fig, ax = plt.subplots(figsize=(4, 3))
    counts = df['target'].value_counts()
    ax.bar(['No Disease (0)', 'Disease (1)'], counts.values,
           color=['steelblue', 'tomato'])
    ax.set_ylabel("Number of Patients")
    ax.set_title("Dataset Balance")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT
# ════════════════════════════════════════════════════════════════
elif page == "🔍 Predict":
    st.title("🔍 Patient Heart Disease Prediction")
    st.markdown("Enter the patient's details below and click **Predict**.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        age      = st.slider("Age", 20, 80, 50)
        sex      = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female (0)" if x==0 else "Male (1)")
        cp       = st.selectbox("Chest Pain Type (cp)",
                                [0,1,2,3],
                                format_func=lambda x: {0:"Typical Angina",1:"Atypical Angina",
                                                        2:"Non-Anginal",3:"Asymptomatic"}[x])
        trestbps = st.slider("Resting Blood Pressure (trestbps)", 80, 200, 120)
        chol     = st.slider("Serum Cholesterol (chol)", 100, 600, 200)

    with col2:
        fbs      = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", [0, 1],
                                format_func=lambda x: "No (0)" if x==0 else "Yes (1)")
        restecg  = st.selectbox("Resting ECG Results (restecg)",
                                [0,1,2],
                                format_func=lambda x: {0:"Normal",1:"ST-T Abnormality",2:"LV Hypertrophy"}[x])
        thalach  = st.slider("Max Heart Rate Achieved (thalach)", 60, 220, 150)
        exang    = st.selectbox("Exercise Induced Angina (exang)", [0, 1],
                                format_func=lambda x: "No (0)" if x==0 else "Yes (1)")

    with col3:
        oldpeak  = st.slider("ST Depression (oldpeak)", 0.0, 6.0, 1.0, step=0.1)
        slope    = st.selectbox("Slope of ST Segment", [0,1,2],
                                format_func=lambda x: {0:"Upsloping",1:"Flat",2:"Downsloping"}[x])
        ca       = st.selectbox("Major Vessels Colored (ca)", [0,1,2,3])
        thal     = st.selectbox("Thalassemia (thal)", [0,1,2,3],
                                format_func=lambda x: {0:"Normal",1:"Fixed Defect",
                                                        2:"Reversible Defect",3:"Unknown"}[x])

    model_choice = st.selectbox("Choose ML Model for Prediction",
                                list(models.keys()))

    st.markdown("---")

    if st.button("🔍 Predict", use_container_width=True):
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                                restecg, thalach, exang, oldpeak, slope, ca, thal]])
        input_sc = scaler.transform(input_data)
        prediction = models[model_choice].predict(input_sc)[0]
        probability = models[model_choice].predict_proba(input_sc)[0]

        st.markdown("---")
        if prediction == 1:
            st.error(f"### ⚠️ Result: HEART DISEASE DETECTED")
            st.error(f"Confidence: {probability[1]*100:.1f}%")
        else:
            st.success(f"### ✅ Result: NO HEART DISEASE DETECTED")
            st.success(f"Confidence: {probability[0]*100:.1f}%")

        c1, c2 = st.columns(2)
        c1.metric("Probability of Disease",   f"{probability[1]*100:.1f}%")
        c2.metric("Probability of No Disease", f"{probability[0]*100:.1f}%")

        fig, ax = plt.subplots(figsize=(4, 2.5))
        ax.barh(['No Disease', 'Disease'], [probability[0], probability[1]],
                color=['steelblue', 'tomato'])
        ax.set_xlim(0, 1)
        ax.set_xlabel('Probability')
        ax.set_title(f'Prediction Confidence — {model_choice}')
        for i, v in enumerate([probability[0], probability[1]]):
            ax.text(v + 0.01, i, f'{v*100:.1f}%', va='center')
        st.pyplot(fig)
        plt.close()

# ════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL RESULTS
# ════════════════════════════════════════════════════════════════
elif page == "📊 Model Results":
    st.title("📊 Model Performance Results")
    st.markdown("---")

    results = {}
    colors_map = {
        "Logistic Regression": "blue",
        "Decision Tree"      : "green",
        "SVM"                : "red",
        "KNN"                : "orange",
        "Random Forest"      : "purple"
    }

    for name, model in models.items():
        y_pred = model.predict(X_test_sc)
        results[name] = {
            "Accuracy" : round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
            "Recall"   : round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
            "F1 Score" : round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        }

    results_df = pd.DataFrame(results).T.reset_index()
    results_df.columns = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score']

    st.markdown("### Supervised Classification Results")
    st.dataframe(results_df.style.highlight_max(
        subset=['Accuracy','Precision','Recall','F1 Score'],
        color='lightgreen'), use_container_width=True)

    st.markdown("---")
    st.markdown("### Accuracy Comparison Bar Chart")
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(results_df['Model'], results_df['Accuracy'],
                  color=['blue','green','red','orange','purple'], alpha=0.8)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Model Accuracy Comparison')
    ax.set_ylim(0, 110)
    ax.set_xticklabels(results_df['Model'], rotation=15, ha='right')
    for bar, val in zip(bars, results_df['Accuracy']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val}%', ha='center', fontweight='bold')
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.markdown("### Confusion Matrix")
    model_choice = st.selectbox("Select model to view Confusion Matrix", list(models.keys()))
    y_pred = models[model_choice].predict(X_test_sc)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    ax.set_title(f'Confusion Matrix — {model_choice}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)
    plt.close()

    tn, fp, fn, tp = cm.ravel()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True Positive (TP)",  tp, help="Correctly predicted disease")
    c2.metric("True Negative (TN)",  tn, help="Correctly predicted no disease")
    c3.metric("False Positive (FP)", fp, help="Predicted disease, actually healthy")
    c4.metric("False Negative (FN)", fn, help="Missed disease cases — dangerous!")

# ════════════════════════════════════════════════════════════════
# PAGE 4 — GRAPHS
# ════════════════════════════════════════════════════════════════
elif page == "📈 Graphs":
    st.title("📈 Visual Analysis")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["ROC Curves", "Feature Analysis", "Data Distribution"])

    with tab1:
        st.markdown("### Comparative ROC Curve — All Models")
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ['blue', 'green', 'red', 'orange', 'purple']
        for (name, model), color in zip(models.items(), colors):
            y_prob = model.predict_proba(X_test_sc)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f'{name} (AUC = {roc_auc:.3f})')
        ax.plot([0,1],[0,1],'k--',lw=1.5, label='Random (AUC=0.500)')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves — All ML Models')
        ax.legend(loc='lower right')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close()

    with tab2:
        st.markdown("### Feature Importance — Random Forest")
        rf = models["Random Forest"]
        feat_imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(7, 5))
        feat_imp.plot(kind='barh', ax=ax, color='steelblue')
        ax.set_title('Feature Importance — Random Forest')
        ax.set_xlabel('Importance Score')
        st.pyplot(fig)
        plt.close()

        st.markdown("### Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
                    ax=ax, linewidths=0.5, annot_kws={"size": 7})
        ax.set_title('Feature Correlation Heatmap')
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.markdown("### Age Distribution by Target")
        fig, ax = plt.subplots(figsize=(7, 4))
        df[df['target']==0]['age'].hist(ax=ax, bins=20, alpha=0.6,
                                        color='steelblue', label='No Disease')
        df[df['target']==1]['age'].hist(ax=ax, bins=20, alpha=0.6,
                                        color='tomato', label='Disease')
        ax.set_xlabel('Age')
        ax.set_ylabel('Count')
        ax.set_title('Age Distribution by Heart Disease Status')
        ax.legend()
        st.pyplot(fig)
        plt.close()

        st.markdown("### Chest Pain Type vs Target")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(data=df, x='cp', hue='target',
                      palette={0:'steelblue', 1:'tomato'}, ax=ax)
        ax.set_title('Chest Pain Type vs Heart Disease')
        ax.set_xlabel('Chest Pain Type')
        ax.legend(title='Target', labels=['No Disease','Disease'])
        st.pyplot(fig)
        plt.close()

# ════════════════════════════════════════════════════════════════
# PAGE 5 — DATASET INFO
# ════════════════════════════════════════════════════════════════
elif page == "📋 Dataset Info":
    st.title("📋 Dataset Information")
    st.markdown("---")

    st.markdown("### First 10 rows of dataset")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Dataset Shape")
        st.write(f"Rows: **{df.shape[0]}**")
        st.write(f"Columns: **{df.shape[1]}**")
        st.write(f"Missing Values: **{df.isnull().sum().sum()}**")

    with c2:
        st.markdown("### Target Distribution")
        st.write(df['target'].value_counts().rename({0:'No Disease', 1:'Disease'}))

    st.markdown("---")
    st.markdown("### Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    st.markdown("---")
    st.markdown("### Feature Descriptions")
    feature_desc = {
        "age"     : "Age of patient (years)",
        "sex"     : "Sex: 1 = Male, 0 = Female",
        "cp"      : "Chest Pain Type: 0=Typical, 1=Atypical, 2=Non-anginal, 3=Asymptomatic",
        "trestbps": "Resting Blood Pressure (mm Hg)",
        "chol"    : "Serum Cholesterol (mg/dl)",
        "fbs"     : "Fasting Blood Sugar > 120 mg/dl: 1=True, 0=False",
        "restecg" : "Resting ECG: 0=Normal, 1=ST-T Abnormality, 2=LV Hypertrophy",
        "thalach" : "Maximum Heart Rate Achieved",
        "exang"   : "Exercise Induced Angina: 1=Yes, 0=No",
        "oldpeak" : "ST Depression Induced by Exercise",
        "slope"   : "Slope of Peak Exercise ST Segment",
        "ca"      : "Number of Major Vessels Colored by Fluoroscopy (0-3)",
        "thal"    : "Thalassemia: 0=Normal, 1=Fixed Defect, 2=Reversible Defect",
        "target"  : "Heart Disease: 1=Disease, 0=No Disease"
    }
    desc_df = pd.DataFrame(list(feature_desc.items()),
                            columns=['Feature', 'Description'])
    st.dataframe(desc_df, use_container_width=True)
