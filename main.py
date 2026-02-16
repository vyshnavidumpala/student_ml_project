import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# -------------------------------
# 1️⃣ Load dataset
# -------------------------------
data = pd.read_csv("dataset.csv")

# Separate features and target
X = data.drop("Placed", axis=1)
y = data["Placed"]

# -------------------------------
# 2️⃣ Split data into train and test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3️⃣ Create and train the model
# -------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------------
# 4️⃣ Evaluate the model
# -------------------------------
predictions = model.predict(X_test)

# Fix for confusion matrix warning
labels = sorted(y.unique())
cm = confusion_matrix(y_test, predictions, labels=labels)

print("Model Evaluation:")
print("-----------------")
print("Accuracy:", accuracy_score(y_test, predictions))
print("Confusion Matrix:\n", cm)
print("-----------------\n")

# -------------------------------
# 5️⃣ Predict for a new student
# -------------------------------
print("\nPredict Placement for a New Student")
cgpa = float(input("Enter CGPA: "))
internships = int(input("Enter number of Internships: "))
projects = int(input("Enter number of Projects: "))
aptitude = float(input("Enter Aptitude Score: "))
communication = float(input("Enter Communication Skill (1-10): "))

# Create DataFrame for prediction
new_student = pd.DataFrame([[cgpa, internships, projects, aptitude, communication]],
                           columns=X.columns)

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("\nPrediction: The student is likely to be PLACED ✅")
else:
    print("\nPrediction: The student is likely NOT placed ❌")
