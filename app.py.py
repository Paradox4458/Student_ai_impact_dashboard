import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.stats import chi2_contingency, f_oneway
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier

st.set_page_config(
    page_title="Student AI Usage & Academic Impact Dashboard",
    layout="wide"
)

@st.cache_data
def load_data():
    try:
        data = pd.read_csv("cleaned_augmented_students.csv")
    except FileNotFoundError:
        data = pd.read_csv("Students.csv")
        data["State"] = data["State"].fillna("Not Specified")
        data["Data_Source"] = "Original"
        data["Num_AI_Tools"] = data["AI_Tools_Used"].apply(lambda x: len(str(x).split(",")))
        data["Num_Use_Cases"] = data["Use_Cases"].apply(lambda x: len(str(x).split(",")))
        data["Grade_Impact_Category"] = pd.cut(
            data["Impact_on_Grades"],
            bins=[-6, -1, 0, 6],
            labels=["Negative", "Neutral", "Positive"]
        ).astype(str)
    return data

@st.cache_resource
def train_predictor(data):
    features = [
        "Stream", "Year_of_Study", "Daily_Usage_Hours", "Trust_in_AI_Tools",
        "Impact_on_Grades", "Do_Professors_Allow_Use", "Preferred_AI_Tool",
        "Awareness_Level", "Device_Used", "Internet_Access", "Num_AI_Tools", "Num_Use_Cases"
    ]
    X = data[features]
    y = data["Willing_to_Pay_for_Access"].map({"Yes": 1, "No": 0})

    num_cols = [
        "Year_of_Study", "Daily_Usage_Hours", "Trust_in_AI_Tools",
        "Impact_on_Grades", "Awareness_Level", "Num_AI_Tools", "Num_Use_Cases"
    ]
    cat_cols = ["Stream", "Do_Professors_Allow_Use", "Preferred_AI_Tool", "Device_Used", "Internet_Access"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", GradientBoostingClassifier(random_state=42))
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe.fit(X_train, y_train)
    acc = pipe.score(X_test, y_test)
    return pipe, acc

df = load_data()

# Sidebar Filters
st.sidebar.header("Filter Dataset")
source_filter = st.sidebar.multiselect(
    "Data Source",
    options=df["Data_Source"].unique().tolist(),
    default=df["Data_Source"].unique().tolist()
)
stream_filter = st.sidebar.multiselect(
    "Academic Stream",
    options=sorted(df["Stream"].unique().tolist()),
    default=sorted(df["Stream"].unique().tolist())
)
year_filter = st.sidebar.multiselect(
    "Year of Study",
    options=sorted(df["Year_of_Study"].unique().tolist()),
    default=sorted(df["Year_of_Study"].unique().tolist())
)
tool_filter = st.sidebar.multiselect(
    "Preferred AI Tool",
    options=sorted(df["Preferred_AI_Tool"].unique().tolist()),
    default=sorted(df["Preferred_AI_Tool"].unique().tolist())
)

filtered_df = df[
    (df["Data_Source"].isin(source_filter)) &
    (df["Stream"].isin(stream_filter)) &
    (df["Year_of_Study"].isin(year_filter)) &
    (df["Preferred_AI_Tool"].isin(tool_filter))
]

st.title("AI Tools Usage, Academic Impact & Willingness to Pay Dashboard")
st.markdown("Interactive analysis of **Original (3,614)** and **Synthetic Augmented (2,500)** student survey records.")

if filtered_df.empty:
    st.warning("No records match your filter selection. Please adjust the sidebar filters.")
    st.stop()

# KPI Row
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Students", f"{len(filtered_df):,}")
col2.metric("Avg Daily Usage", f"{filtered_df['Daily_Usage_Hours'].mean():.2f} hrs")
col3.metric("Avg Trust Score (1-5)", f"{filtered_df['Trust_in_AI_Tools'].mean():.2f}")
col4.metric("Avg Grade Impact (-5 to +5)", f"{filtered_df['Impact_on_Grades'].mean():.2f}")
wtp_pct = (filtered_df["Willing_to_Pay_for_Access"] == "Yes").mean() * 100
col5.metric("Willing to Pay (%)", f"{wtp_pct:.1f}%")

st.divider()

tab1, tab2, tab3 = st.tabs(["Exploratory Analytics", "Statistical & Cohort Insights", "Live ML Simulator"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        tool_counts = filtered_df["Preferred_AI_Tool"].value_counts().reset_index()
        tool_counts.columns = ["Preferred_AI_Tool", "Count"]
        fig1 = px.bar(
            tool_counts, x="Preferred_AI_Tool", y="Count", color="Preferred_AI_Tool",
            title="Preferred AI Tools Among Students", text_auto=True
        )
        fig1.update_layout(showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)

    with c2:
        stream_impact = filtered_df.groupby("Stream", as_index=False)["Impact_on_Grades"].mean().sort_values("Impact_on_Grades", ascending=False)
        fig2 = px.bar(
            stream_impact, x="Stream", y="Impact_on_Grades", color="Impact_on_Grades",
            color_continuous_scale="RdYlGn", title="Average Impact on Grades by Academic Stream"
        )
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig3 = px.box(
            filtered_df, x="Grade_Impact_Category", y="Daily_Usage_Hours", color="Grade_Impact_Category",
            category_orders={"Grade_Impact_Category": ["Negative", "Neutral", "Positive"]},
            title="Daily Usage Hours Across Grade Impact Categories"
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        prof_wtp = filtered_df.groupby(["Do_Professors_Allow_Use", "Willing_to_Pay_for_Access"]).size().reset_index(name="Count")
        fig4 = px.bar(
            prof_wtp, x="Do_Professors_Allow_Use", y="Count", color="Willing_to_Pay_for_Access",
            barmode="group", title="Willingness to Pay vs. Professor Permission"
        )
        st.plotly_chart(fig4, use_container_width=True)

with tab2:
    st.subheader("Top Individual AI Use Cases (Multi-Label Breakdown)")
    exploded_cases = filtered_df["Use_Cases"].str.split(",").explode().str.strip().value_counts().head(10).reset_index()
    exploded_cases.columns = ["Use_Case", "Mentions"]
    fig5 = px.bar(
        exploded_cases, x="Mentions", y="Use_Case", orientation="h",
        title="Top 10 Student AI Use Cases", color="Mentions"
    )
    fig5.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Automated Statistical Hypothesis Tests (Current Filtered View)")
    if filtered_df["Stream"].nunique() > 1 and filtered_df["Willing_to_Pay_for_Access"].nunique() > 1:
        ct = pd.crosstab(filtered_df["Stream"], filtered_df["Willing_to_Pay_for_Access"])
        chi2, p_val, _, _ = chi2_contingency(ct)
        st.info(f"Chi-Square Test (Stream vs. Willingness to Pay): chi2 = {chi2:.3f}, p = {p_val:.4f}")
    groups = [g["Daily_Usage_Hours"].values for _, g in filtered_df.groupby("Grade_Impact_Category") if len(g) > 1]
    if len(groups) >= 2:
        f_stat, p_anova = f_oneway(*groups)
        st.info(f"One-Way ANOVA (Daily Usage Hours across Grade Impact Categories): F = {f_stat:.3f}, p = {p_anova:.4f}")

with tab3:
    st.subheader("Predict Student Willingness to Pay for AI Access")
    model, test_acc = train_predictor(df)
    st.caption(f"Model: Gradient Boosting Classifier (Test Accuracy: {test_acc*100:.2f}%)")

    p1, p2, p3 = st.columns(3)
    with p1:
        in_stream = st.selectbox("Stream", sorted(df["Stream"].unique()))
        in_year = st.selectbox("Year of Study", [1, 2, 3, 4])
        in_tool = st.selectbox("Preferred AI Tool", sorted(df["Preferred_AI_Tool"].unique()))
        in_prof = st.selectbox("Do Professors Allow Use?", ["Yes", "No"])
    with p2:
        in_hours = st.slider("Daily Usage Hours", 0.5, 5.0, 2.5, 0.1)
        in_trust = st.slider("Trust in AI Tools (1-5)", 1, 5, 3)
        in_impact = st.slider("Impact on Grades (-5 to +5)", -5, 5, 1)
        in_aware = st.slider("Awareness Level (1-10)", 1, 10, 6)
    with p3:
        in_device = st.selectbox("Device Used", sorted(df["Device_Used"].unique()))
        in_net = st.selectbox("Internet Access", sorted(df["Internet_Access"].unique()))
        in_ntools = st.number_input("Number of AI Tools Used", 1, 5, 2)
        in_ncases = st.number_input("Number of Use Cases", 1, 6, 2)

    input_df = pd.DataFrame([{
        "Stream": in_stream,
        "Year_of_Study": in_year,
        "Daily_Usage_Hours": in_hours,
        "Trust_in_AI_Tools": in_trust,
        "Impact_on_Grades": in_impact,
        "Do_Professors_Allow_Use": in_prof,
        "Preferred_AI_Tool": in_tool,
        "Awareness_Level": in_aware,
        "Device_Used": in_device,
        "Internet_Access": in_net,
        "Num_AI_Tools": in_ntools,
        "Num_Use_Cases": in_ncases
    }])

    prob = model.predict_proba(input_df)[0][1]
    pred_label = "Yes (Willing to Pay)" if prob >= 0.5 else "No (Not Willing to Pay)"
    st.success(f"Prediction: {pred_label} | Probability: {prob*100:.1f}%")
