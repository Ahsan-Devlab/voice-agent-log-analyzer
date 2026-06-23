import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

st.set_page_config(page_title="Voice Agent Log Analyzer", page_icon="🛡️")
st.title("🎙️ Voice Agent Log Analyzer")
st.write("Upload server logs to detect malicious attacks using SVM and Grid Search.")

uploaded_file = st.file_uploader("Upload your server log file (CSV format)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### Preview of Uploaded Logs", df.head())

    X= df[['packet_size', 'request_rate']]
    y = df['status']

    st.write("----")
    st.write("### Training AI Model")

    #Setting up Grid Search CV

    param_grid = {
        'C': [0.1, 1,10, 90],
        'kernel': ['linear', 'rbf']
    }
    grid = GridSearchCV(SVC(), param_grid, refit=True, cv=5)
    grid.fit(X, y)
    st.success(f"Training Complete! Best Settings Found: **{grid.best_params_}**")
    st.subheader("SVM Decision Boundary")

    fig, ax = plt.subplots(figsize=(8, 5))

    x_min, x_max = X['packet_size'].min() - 50, X['packet_size'].max() + 50
    y_min, y_max = X['request_rate'].min() - 5, X['request_rate'].max() + 5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 2), np.arange(y_min, y_max, 0.5))

    Z = grid.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    scatter = ax.scatter(X['packet_size'], X['request_rate'], c=y, cmap='coolwarm', edgecolors='k')
    
    ax.set_xlabel("Packet Size (KB)")
    ax.set_ylabel("Request Rate (req/sec)")
    ax.set_title("Safe (Blue) vs Malicious (Red) Traffic")
    
    st.pyplot(fig)
else:
    st.info("Please upload the CSV file from the sidebar to begin analysis.")