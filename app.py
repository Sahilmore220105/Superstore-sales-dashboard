import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Superstore Sales Dashboard",
    layout="wide"
)

# DARK THEME CSS
st.markdown(
    """
    <style>
    body {
        background-color: #121212;
        color: #ffffff;
        font-family: 'Segoe UI', sans-serif;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 3em;
    }
    .stDataFrame th {
        background-color: #333333;
        color: white;
    }
    .sidebar .sidebar-content {
        background-color: #1E1E1E;
        color: white;
        border-radius: 10px;
        padding: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🛒 Superstore Sales Analysis & Prediction Dashboard")
st.caption("Dynamic visualization + user-controlled ML prediction")

sns.set_theme(style="whitegrid")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_sales.csv")
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["year"] = df["order_date"].dt.year
    df["month"] = df["order_date"].dt.month
    df["year_month"] = df["order_date"].dt.to_period("M")
    return df

df = load_data()

# --------------------------------------------------
# SIDEBAR CONTROLS (USER DECIDES)
# --------------------------------------------------
st.sidebar.header("🎛 Prediction & Control Panel")
model_choice = st.sidebar.selectbox(
    "Select ML Model",
    ["Linear Regression", "Ridge Regression", "Random Forest"]
)
future_months = st.sidebar.slider(
    "Months to Predict",
    min_value=1,
    max_value=12,
    value=6
)
selected_category = st.sidebar.selectbox(
    "Select Category for Prediction",
    df['category'].unique()
)

# --------------------------------------------------
# PREPARE MONTHLY DATA FOR ML
# --------------------------------------------------
monthly = df.groupby("year_month")["sales"].sum().reset_index()
monthly["time_index"] = np.arange(len(monthly))

X = monthly[["time_index"]]
y = monthly["sales"]

# --------------------------------------------------
# MODEL SELECTION
# --------------------------------------------------
if model_choice == "Linear Regression":
    model = LinearRegression()
elif model_choice == "Ridge Regression":
    model = Ridge(alpha=1.0)
else:
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

model.fit(X, y)

# --------------------------------------------------
# FUTURE PREDICTION
# --------------------------------------------------
future_index = np.arange(len(X), len(X) + future_months).reshape(-1, 1)
future_sales = model.predict(future_index)

# --------------------------------------------------
# COMBINE ACTUAL + PREDICTED
# --------------------------------------------------
combined_df = pd.DataFrame({
    "Time": np.concatenate([X["time_index"], future_index.flatten()]),
    "Sales": np.concatenate([y, future_sales]),
    "Type": ["Actual"] * len(y) + ["Predicted"] * len(future_sales)
})

# --------------------------------------------------
# DASHBOARD VISUALIZATIONS (BEFORE PREDICTION)
# --------------------------------------------------
st.subheader("📊 Sales Visualizations")

row1 = st.columns(3)
row2 = st.columns(3)

# 1️⃣ Bar Chart – Sales by Category
with row1[0]:
    st.markdown("**Sales by Category**")
    fig, ax = plt.subplots(figsize=(4, 3))
    df.groupby("category")["sales"].sum().plot(kind="bar", ax=ax, color="#1f77b4")
    ax.set_ylabel("Sales")
    st.pyplot(fig)

# 2️⃣ Pie Chart – Category Contribution
with row1[1]:
    st.markdown("**Category Contribution**")
    fig, ax = plt.subplots(figsize=(4, 3))
    df.groupby("category")["sales"].sum().plot(kind="pie", autopct="%1.1f%%", ax=ax, colors=["#ff9999","#66b3ff","#99ff99"])
    ax.set_ylabel("")
    st.pyplot(fig)

# 3️⃣ Line Chart – Dynamic Trend (CHANGES WITH PREDICTION)
with row1[2]:
    st.markdown("**Sales Trend (Actual + Predicted)**")
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.lineplot(data=combined_df, x="Time", y="Sales", hue="Type", marker="o", ax=ax, palette=["#FF6347","#00FA9A"])
    st.pyplot(fig)

# 4️⃣ Heatmap – Month vs Year
with row2[0]:
    st.markdown("**Sales Heatmap (Month vs Year)**")
    pivot = df.pivot_table(values="sales", index="year", columns="month", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt=".0f", ax=ax)
    st.pyplot(fig)

# 5️⃣ Box Plot – Sales Distribution
with row2[1]:
    st.markdown("**Sales Distribution**")
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.boxplot(y=df["sales"], ax=ax, color="#FFA500")
    st.pyplot(fig)

# 6️⃣ Forecast Focus View
with row2[2]:
    st.markdown("**Forecast Focus**")
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(X, y, label="Actual", color="#1f77b4")
    ax.plot(future_index, future_sales, "--", label="Predicted", color="#FF6347")
    ax.legend()
    st.pyplot(fig)

# --------------------------------------------------
# PREDICTION TABLE
# --------------------------------------------------
st.subheader("📈 Predicted Sales Values")
pred_df = pd.DataFrame({
    "Future Month Index": future_index.flatten(),
    "Predicted Sales": future_sales
})
st.dataframe(pred_df, use_container_width=True)

# --------------------------------------------------
# POST-PREDICTION CALCULATIONS
# --------------------------------------------------
st.subheader("📊 Post-Prediction Visuals (Category-wise)")

# Calculate predicted difference
predicted_diff = future_sales.sum() - y[-future_months:].sum()
updated_df = df.groupby("category")["sales"].sum().reset_index()
updated_df.loc[updated_df["category"] == selected_category, "sales"] += predicted_diff

# 1️⃣ Updated Pie Chart
st.markdown("**Updated Category Contribution After Prediction**")
fig_pie = px.pie(updated_df, names="category", values="sales",
                 title="Category Distribution (Post Prediction)",
                 color_discrete_sequence=px.colors.sequential.Darkmint)
fig_pie.update_traces(textinfo='percent+label', pull=[0.05]*len(updated_df))
st.plotly_chart(fig_pie, use_container_width=True)

# 2️⃣ Updated Bar Chart
st.markdown("**Updated Sales by Category**")
fig_bar = px.bar(updated_df, x="category", y="sales", color="sales",
                 color_continuous_scale="Viridis", title="Sales by Category (Post Prediction)")
st.plotly_chart(fig_bar, use_container_width=True)

# 3️⃣ Updated Heatmap by Region & Category
st.markdown("**Updated Region vs Category Heatmap**")
heatmap_data = df.pivot_table(values="sales", index="region", columns="category", aggfunc="sum")

# Safely add predicted difference to selected category column
if selected_category in heatmap_data.columns:
    heatmap_data[selected_category] += predicted_diff

fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="mako", ax=ax)
st.pyplot(fig)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.success(
    f"Model used: **{model_choice}** | "
    f"Prediction horizon: **{future_months} months** | "
    f"Category Focus: **{selected_category}**"
)
