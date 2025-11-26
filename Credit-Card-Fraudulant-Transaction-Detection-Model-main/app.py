import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import streamlit as st



data = pd.read_csv('creditcard.csv')


legit = data[data.Class == 0]
fraud = data[data.Class == 1]


legit_sample = legit.sample(n=len(fraud), random_state=2)
data = pd.concat([legit_sample, fraud], axis=0)


X = data.drop(columns="Class", axis=1)
y = data["Class"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2)


model = LogisticRegression()
model.fit(X_train, y_train)


train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, model.predict(X_test))

precision = precision_score(y_test, model.predict(X_test))
recall = recall_score(y_test, model.predict(X_test))
f1 = f1_score(y_test, model.predict(X_test))



st.title("Credit Card Fraud Detection System")

st.subheader("📊 Model Evaluation Metrics")
st.write(f"**Train Accuracy:** {train_acc*100:.2f}%")
st.write(f"**Test Accuracy:** {test_acc*100:.2f}%")
st.write(f"**Precision:** {precision*100:.2f}%")
st.write(f"**Recall:** {recall*100:.2f}%")
st.write(f"**F1-Score:** {f1*100:.2f}%")

st.markdown("---")

st.write("🔽 Enter comma-separated values for a transaction:")

input_df = st.text_input('Input All Features (comma-separated)')
input_df_lst = input_df.split(',')

submit = st.button("Predict")

if submit:
    try:
        features = np.array(input_df_lst, dtype=np.float64)
        prediction = model.predict(features.reshape(1,-1))

        if prediction[0] == 0:
            st.success("✅ Legitimate Transaction")
        else:
            st.error("🚨 Fraudulent Transaction Detected")
    except:
        st.error("⚠️ Please enter all features correctly!")


#-1.3598071336738,1.19185711131486,-0.3580906520007,1.46246723947547,-0.966271711572087,-0.185226008082898,-1.2326219700892,-0.208037781160366,-0.638671952771851,0.101288021253234,-0.339846475529127,0.167170404418143,0.125894532368176,-0.00898309914322831,0.0147241691924927,-0.567975322184479,-0.004501424392896,-0.121480658927025,-1.42654531920595,-0.0329872047843132,0.0572327847849484,-0.0221447982775535,0.0810802569229442,0.405570293328307,0.251412098239705,-0.018306777944153,0.277837575558899,-0.110473910188767,149.62,2.69
        

 #-1.3598071336738,1.19185711131486,-0.3580906520007,1.46246723947547,-0.966271711572087,-0.185226008082898,-1.2326219700892,-0.208037781160366,-0.638671952771851,0.101288021253234,-0.339846475529127,0.167170404418143,0.125894532368176,-0.00898309914322831,0.0147241691924927,-0.567975322184479,-0.004501424392896,-0.121480658927025,-1.42654531920595,-0.0329872047843132,0.0572327847849484,-0.0221447982775535,0.0810802569229442,0.405570293328307,0.251412098239705,-0.018306777944153,0.277837575558899,-0.110473910188767,149.62,2.69
       