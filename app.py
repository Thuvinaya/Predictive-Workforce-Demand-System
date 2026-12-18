import streamlit as st
import pandas as pd
import re
from sklearn.linear_model import LinearRegression

# PAGE SETTINGS
st.set_page_config(
    page_title="Demand Dynamics",
    page_icon="📊",
    layout="wide"
)

st.title("📊 DEMAND DYNAMICS")
st.subheader("Predictive Workforce Demand System")
st.write(
    "Detect emerging skills. Predict future demand. "
    "Identify skill gaps and recommend training."
)

# LOAD DATA
@st.cache_data
def load_data():
    jobs = pd.read_csv("job_postings.csv")
    software = pd.read_csv("software_skills.csv")

    if "job_title" not in jobs.columns:
        raise ValueError("job_title column not found.")

    if "first_seen" in jobs.columns:
        jobs["first_seen"] = pd.to_datetime(
            jobs["first_seen"], errors="coerce"
        )
    else:
        jobs["first_seen"] = pd.NaT

    jobs["job_title"] = jobs["job_title"].fillna("").astype(str)
    software.columns = software.columns.str.strip()

    return jobs, software

try:
    jobs, software_skills_df = load_data()
except Exception as e:
    st.error(f"Dataset loading failed: {e}")
    st.stop()

st.success(f"Dataset loaded: {len(jobs):,} job postings")

# SKILLS
skills = [
    "Machine Learning", "Database", "AI", "Data Engineering",
    "Data Science", "MLOps", "Python", "SQL", "AWS", "Azure",
    "Java", "Artificial Intelligence", "Scala", "Spark", "NLP",
    "Cyber Security", "Deep Learning"
]

def find_skill(title, skill):
    aliases = {
        "Machine Learning": ["Machine Learning", "ML"],
        "Cyber Security": ["Cyber Security", "Cybersecurity"],
        "Database": ["Database", "DBA"],
        "NLP": ["NLP", "Natural Language Processing"],
        "AI": ["AI"]
    }

    for term in aliases.get(skill, [skill]):
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        if re.search(pattern, str(title), re.IGNORECASE):
            return True
    return False

# JOB TITLE MATCHES
demand_counts = {}

for skill in skills:
    demand_counts[skill] = int(
        jobs["job_title"].apply(
            lambda title: find_skill(title, skill)
        ).sum()
    )

demand_df = pd.DataFrame({
    "Skill": list(demand_counts.keys()),
    "Job Matches": list(demand_counts.values())
}).sort_values("Job Matches", ascending=False)

# FUTURE DEMAND PREDICTION
monthly_jobs = jobs.dropna(subset=["first_seen"]).copy()
monthly_jobs["Month"] = monthly_jobs["first_seen"].dt.to_period("M")
months = sorted(monthly_jobs["Month"].unique())

predictions = {}

for skill in skills:
    matched = monthly_jobs[
        monthly_jobs["job_title"].apply(
            lambda title: find_skill(title, skill)
        )
    ]

    monthly_counts = (
        matched.groupby("Month")
        .size()
        .reindex(months, fill_value=0)
    )

    if len(months) >= 2:
        X = [[i] for i in range(len(months))]
        y = monthly_counts.tolist()
        model = LinearRegression()
        model.fit(X, y)
        prediction = model.predict([[len(months)]])[0]
        predictions[skill] = max(0.0, float(prediction))
    else:
        predictions[skill] = float(demand_counts[skill])

# DASHBOARD DATA
df = demand_df.copy()
df["Predicted Demand"] = df["Skill"].map(predictions)

max_demand = df["Predicted Demand"].max()

if max_demand > 0:
    df["Future Demand Index"] = (
        df["Predicted Demand"] / max_demand * 100
    )
else:
    df["Future Demand Index"] = 0.0

# DEMO READINESS
workforce_readiness = 45
df["Workforce Readiness"] = workforce_readiness
df["Skill Gap"] = (
    df["Future Demand Index"] - workforce_readiness
)

def get_priority(gap):
    if gap > 30:
        return "HIGH"
    elif gap > 10:
        return "MEDIUM"
    return "LOW"

df["Priority"] = df["Skill Gap"].apply(get_priority)

training = {
    "Machine Learning": "Machine Learning Training",
    "Database": "SQL & Database Training",
    "AI": "Artificial Intelligence Training",
    "Artificial Intelligence": "Artificial Intelligence Training",
    "Data Engineering": "Data Engineering Training",
    "Data Science": "Data Science Training",
    "Python": "Python Programming Training",
    "SQL": "SQL Training",
    "MLOps": "MLOps Training",
    "Cyber Security": "Cyber Security Training",
    "Deep Learning": "Deep Learning Training",
    "AWS": "Cloud Computing Training",
    "Azure": "Cloud Computing Training",
    "Java": "Java Programming Training",
    "Scala": "Scala Programming Training",
    "Spark": "Apache Spark Training",
    "NLP": "Natural Language Processing Training"
}

def get_recommendation(row):
    if row["Priority"] == "HIGH":
        return training.get(row["Skill"], "Advanced Skill Training")
    elif row["Priority"] == "MEDIUM":
        return training.get(row["Skill"], "Skill Development Program")
    return "Continue Current Learning"

df["Recommendation"] = df.apply(get_recommendation, axis=1)

# WORKFORCE OVERVIEW
st.markdown("## Workforce Overview")

c1, c2, c3 = st.columns(3)
c1.metric("Job Postings", f"{len(jobs):,}")
c2.metric("Top Skill Match", demand_df.iloc[0]["Skill"])
c3.metric("Skills Analysed", len(skills))

# SKILL DEMAND
st.markdown("## 1. Skill Demand Radar")
st.bar_chart(
    demand_df.head(10).set_index("Skill")["Job Matches"]
)
st.caption("Counts represent matches in job titles, not verified skills in full descriptions.")

# FUTURE PREDICTION
st.markdown("## 2. Future Demand Prediction")
st.bar_chart(
    df.sort_values("Future Demand Index", ascending=False)
      .head(10).set_index("Skill")["Future Demand Index"]
)
st.caption("Experimental next-month estimate. Index is relative from 0–100, not a job-market percentage.")

# SKILL GAP
st.markdown("## 3. Skill Gap Analysis")
st.dataframe(
    df[
        ["Skill", "Job Matches", "Predicted Demand",
         "Future Demand Index", "Workforce Readiness",
         "Skill Gap", "Priority"]
    ].round(2),
    use_container_width=True,
    hide_index=True
)
st.caption("Workforce readiness of 45% is a demo value, not measured student data.")

# TRAINING RECOMMENDATIONS
st.markdown("## 4. Training Recommendations")
priority_df = df[df["Priority"].isin(["HIGH", "MEDIUM"])]

if priority_df.empty:
    st.info("No HIGH or MEDIUM priority skills identified.")
else:
    st.dataframe(
        priority_df[["Skill", "Priority", "Recommendation"]],
        use_container_width=True,
        hide_index=True
    )

# REFERENCE DATA — COLLAPSED TO AVOID CLUTTER
with st.expander("Software Skills Reference and Search"):
    st.write("Reference dataset: software_skills.csv")

    search = st.text_input("Search for a software skill")

    if search:
        mask = software_skills_df.astype(str).apply(
            lambda col: col.str.contains(
                re.escape(search), case=False, na=False
            )
        ).any(axis=1)

        results = software_skills_df[mask]

        if results.empty:
            st.info("No matching reference records found.")
        else:
            st.dataframe(
                results.head(20),
                use_container_width=True,
                hide_index=True
            )

# SYSTEM FLOW
with st.expander("How Demand Dynamics Works"):
    st.write(
        "Job Postings → Skill Matching → Demand Analysis → "
        "Future Prediction → Skill Gap → Training Recommendation"
    )

st.caption("DEMAND DYNAMICS | Predictive Workforce Demand System")