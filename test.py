# Task 4 — Student Pass/Fail Prediction using Logistic Regression



import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# --- Load data ---
df = pd.read_csv("students.csv")

# --- Step 1: Prepare Data ---
feature_cols = ['math', 'science', 'english', 'history', 'pe', 'attendance_pct', 'study_hours_per_day']
X = df[feature_cols]
y = df['passed']

# split into train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Step 2: Train Model ---
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

train_acc = model.score(X_train_scaled, y_train)
print(f"Training accuracy: {train_acc:.2f}")

# --- Step 3: Evaluate Model ---
y_pred = model.predict(X_test_scaled)
test_acc = model.score(X_test_scaled, y_test)
print(f"Test accuracy: {test_acc:.2f}\n")

# printing results for each test student
print("Test set predictions:")
for idx, pred in zip(X_test.index, y_pred):
    student_name = df.loc[idx, 'name']
    actual = y_test.loc[idx]
    result = "✅ correct" if pred == actual else "❌ wrong"
    print(f"{student_name}: Actual={actual}, Predicted={pred} -> {result}")

# --- Step 4: Feature Importance ---
coeffs = model.coef_[0]
features = feature_cols
feat_coef = list(zip(features, coeffs))

# sort by absolute value
feat_coef_sorted = sorted(feat_coef, key=lambda x: abs(x[1]), reverse=True)

print("\nFeature coefficients (sorted by importance):")
for f, c in feat_coef_sorted:
    print(f"{f}: {c:.3f}")

# horizontal bar chart
colors = ['green' if c > 0 else 'red' for _, c in feat_coef_sorted]
plt.figure(figsize=(8,5))
plt.barh([f for f,_ in feat_coef_sorted], [c for _,c in feat_coef_sorted], color=colors)
plt.xlabel("Coefficient Value")
plt.title("Feature Importance in Logistic Regression")
plt.gca().invert_yaxis()  # largest on top
plt.show()

# --- Step 5: Predict for a new student ---
# Use a DataFrame to avoid StandardScaler warning
new_student = [[75, 70, 68, 65, 80, 82, 3.2]]  # order must match feature_cols
new_student_df = pd.DataFrame(new_student, columns=feature_cols)
new_student_scaled = scaler.transform(new_student_df)

pred_new = model.predict(new_student_scaled)[0]
prob_new = model.predict_proba(new_student_scaled)[0]

print("\nNew student prediction:")
print(f"Predicted: {'Pass' if pred_new==1 else 'Fail'}")
print(f"Probability: Pass={prob_new[1]:.2f}, Fail={prob_new[0]:.2f}")

#Task 3 — Data Visualization with Seaborn 

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# load data
df = pd.read_csv("students.csv")

# subjects for avg column
subject_cols = ['math', 'science', 'english', 'history', 'pe']
df['avg_score'] = df[subject_cols].mean(axis=1)

# --- 1. Bar plots for math and science split by Pass/Fail ---

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))

sns.barplot(data=df, x='passed', y='math', ax=ax1)
ax1.set_title("Average Math Score by Pass/Fail")
ax1.set_xlabel("Passed")
ax1.set_ylabel("Math Score")

sns.barplot(data=df, x='passed', y='science', ax=ax2)
ax2.set_title("Average Science Score by Pass/Fail")
ax2.set_xlabel("Passed")
ax2.set_ylabel("Science Score")

plt.tight_layout()
plt.savefig("seaborn_barplots.png")
plt.show()


# --- 2. Scatter plot with regression line ---

plt.figure(figsize=(7,5))

# Pass students
sns.regplot(data=df[df['passed']==1], x='attendance_pct', y='avg_score', label='Pass', scatter_kws={'s':50}, line_kws={'color':'blue'})

# Fail students
sns.regplot(data=df[df['passed']==0], x='attendance_pct', y='avg_score', label='Fail', scatter_kws={'s':50}, line_kws={'color':'red'})

plt.title("Attendance vs Average Score with Regression Line")
plt.xlabel("Attendance (%)")
plt.ylabel("Average Score")
plt.legend()
plt.savefig("seaborn_scatter.png")
plt.show()


# --- Student comment comparing Seaborn vs Matplotlib ---
# Using Seaborn felt easier for quickly adding regression lines and colored points by group.
# Bar plots were faster to create and looked nicer without manually adjusting many parameters.

#Task 2 — Data Visualization with Matplotlib 

import pandas as pd
import matplotlib.pyplot as plt

# load data
df = pd.read_csv("students.csv")

# subjects
subject_cols = ['math', 'science', 'english', 'history', 'pe']

# average column
df['avg_score'] = df[subject_cols].mean(axis=1)


# --- 1. Bar Chart ---

avg_scores = df[subject_cols].mean()

plt.figure()
plt.bar(subject_cols, avg_scores)

plt.title("Average score per subject")
plt.xlabel("Subjects")
plt.ylabel("Average score")

plt.savefig("plot1_bar.png")
plt.show()


# --- 2. Histogram (math scores) ---

plt.figure()
plt.hist(df['math'], bins=5)

mean_math = df['math'].mean()
plt.axvline(mean_math, linestyle='dashed')

plt.title("Math score distribution")
plt.xlabel("Math score")
plt.ylabel("Frequency")

plt.savefig("plot2_hist.png")
plt.show()


# --- 3. Scatter Plot ---

pass_data = df[df['passed'] == 1]
fail_data = df[df['passed'] == 0]

plt.figure()

plt.scatter(pass_data['study_hours_per_day'], pass_data['avg_score'], label="Pass")
plt.scatter(fail_data['study_hours_per_day'], fail_data['avg_score'], label="Fail")

plt.title("Study hours vs Average score")
plt.xlabel("Study hours per day")
plt.ylabel("Average score")

plt.legend()

plt.savefig("plot3_scatter.png")
plt.show()


# --- 4. Box Plot ---

pass_att = pass_data['attendance_pct'].tolist()
fail_att = fail_data['attendance_pct'].tolist()

plt.figure()
plt.boxplot([pass_att, fail_att], labels=["Pass", "Fail"])

plt.title("Attendance comparison")
plt.ylabel("Attendance %")

plt.savefig("plot4_box.png")
plt.show()


# --- 5. Line Plot ---

plt.figure()

plt.plot(df['name'], df['math'], marker='o', label="Math")
plt.plot(df['name'], df['science'], marker='x', label="Science")

plt.title("Math and Science scores")
plt.xlabel("Students")
plt.ylabel("Score")

plt.xticks(rotation=45)
plt.legend()

plt.savefig("plot5_line.png")
plt.show()

# Task 1 - Python File Operations

import pandas as pd

# load dataset
df = pd.read_csv("students.csv")

print("--- First 5 rows ---")
print(df.head())


print("\n--- Shape of data ---")
print(df.shape)


print("\n--- Data types ---")
print(df.dtypes)


print("\n--- Summary statistics ---")
print(df.describe())


print("\n--- Pass / Fail count ---")
print(df["passed"].value_counts())


# subjects list
subjects = ['math', 'science', 'english', 'history', 'pe']

# average marks for passed students
print("\n--- Average marks (Passed students) ---")
passed_avg = df[df["passed"] == 1][subjects].mean()
print(passed_avg)

# average marks for failed students
print("\n--- Average marks (Failed students) ---")
failed_avg = df[df["passed"] == 0][subjects].mean()
print(failed_avg)


# find top student (based on overall average)
df["avg_score"] = df[subjects].mean(axis=1)

top_student = df.loc[df["avg_score"].idxmax()]

print("\n--- Top student ---")
print("Name:", top_student["name"])
print("Average score:", round(top_student["avg_score"], 2))