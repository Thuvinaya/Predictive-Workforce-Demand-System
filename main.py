import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# ==========================================
# 1. LOAD DATASETS
# ==========================================

jobs = pd.read_csv("job_postings.csv")

jobs["first_seen"] = pd.to_datetime(
    jobs["first_seen"],
    errors="coerce"
)


# ==========================================
# 2. SKILLS TO DETECT
# ==========================================

skills = [
    "Python",
    "Java",
    "Scala",
    "SQL",
    "Spark",
    "Azure",
    "AWS",
    "Machine Learning",
    "Deep Learning",
    "Data Engineering",
    "Data Science",
    "MLOps",
    "Database",
    "Cyber Security",
    "NLP",
    "Artificial Intelligence",
    "AI"
]


# ==========================================
# 3. SKILL DEMAND ANALYSIS
# ==========================================

results = []

for skill in skills:

    count = jobs["job_title"].astype(str).str.contains(
        skill,
        case=False,
        na=False
    ).sum()

    results.append([skill, count])


result = pd.DataFrame(
    results,
    columns=["Skill", "Demand"]
)

result = result.sort_values(
    by="Demand",
    ascending=False
)


print("\n===== SKILL DEMAND =====")
print(result.to_string(index=False))


# ==========================================
# 4. TOP 10 SKILLS GRAPH
# ==========================================

top10 = result.head(10)

plt.figure(figsize=(10, 5))

plt.bar(
    top10["Skill"],
    top10["Demand"]
)

plt.title("Top Demanded Skills")
plt.xlabel("Skills")
plt.ylabel("Demand")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# ==========================================
# 5. PREPARE MONTHLY DATA
# ==========================================

jobs = jobs.dropna(
    subset=["first_seen"]
)

jobs["month"] = jobs[
    "first_seen"
].dt.to_period("M").astype(str)


# Top 5 skills for prediction
top_skills = result.head(5)["Skill"].tolist()


# ==========================================
# 6. FUTURE DEMAND PREDICTION
# ==========================================

print("\n===== FUTURE DEMAND PREDICTION =====")

predictions = {}

for skill in top_skills:

    monthly = []

    for month in sorted(
        jobs["month"].unique()
    ):

        count = jobs[
            (jobs["month"] == month) &
            (
                jobs["job_title"]
                .astype(str)
                .str.contains(
                    skill,
                    case=False,
                    na=False
                )
            )
        ].shape[0]

        monthly.append(count)


    # Linear Regression

    X = [
        [i]
        for i in range(len(monthly))
    ]

    y = monthly

    model = LinearRegression()

    model.fit(X, y)


    # Predict next month

    next_month = [
        [len(monthly)]
    ]

    prediction = model.predict(
        next_month
    )[0]


    predictions[skill] = prediction

    print(
        f"{skill}: {prediction:.0f}"
    )


# ==========================================
# 7. SKILL GAP ANALYSIS
# ==========================================

print("\n===== SKILL GAP ANALYSIS =====")


# Demo workforce readiness
# This is NOT from the current dataset

workforce_readiness = 45


# Find maximum predicted demand

max_demand = max(
    predictions.values()
)


for skill, prediction in predictions.items():

    # Convert demand into percentage index

    demand_percentage = (
        prediction / max_demand
    ) * 100


    # Calculate skill gap

    gap = (
        demand_percentage
        - workforce_readiness
    )


    # Training priority

    if gap > 30:

        priority = "HIGH"

    elif gap > 10:

        priority = "MEDIUM"

    else:

        priority = "LOW"


    print(
        f"{skill}: "
        f"Demand={demand_percentage:.1f}% | "
        f"Readiness={workforce_readiness}% | "
        f"Gap={gap:.1f}% | "
        f"Priority={priority}"
    )
    # ==========================================
    # 8. TRAINING RECOMMENDATION
    # ==========================================

print("\n===== TRAINING RECOMMENDATION =====")

training = {
        "Machine Learning": "Machine Learning Training",
        "Database": "SQL & Database Training",
        "AI": "Artificial Intelligence Training",
        "Data Engineering": "Data Engineering Training",
        "Data Science": "Data Science Training"
    }

for skill, prediction in predictions.items():

        demand_percentage = (
                                    prediction / max_demand
                            ) * 100

        gap = (
                demand_percentage
                - workforce_readiness
        )

        if gap > 30:
            priority = "HIGH"
        elif gap > 10:
            priority = "MEDIUM"
        else:
            priority = "LOW"

        if priority == "HIGH":
            action = training.get(
                skill,
                "Advanced Skill Training"
            )

        elif priority == "MEDIUM":
            action = training.get(
                skill,
                "Skill Development Program"
            )

        else:
            action = "Continue Current Learning"

        print(
            f"{skill}: "
            f"Priority={priority} | "
            f"Recommendation={action}"
        )



print("\n===== ANALYSIS COMPLETED =====")