import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Step 1: Load the preprocessed data
print("Loading data...")
data = pd.read_csv("Diabetes_Preprocessed_data.csv")  # Ensure this file is in the same directory

# Step 2: Map smoking_history to numeric values
print("Mapping smoking history to numeric values...")
smoking_mapping = {
    "never": 0,
    "former": 1,
    "current": 2,
    "not current": 3,
    "ever": 4,
    "Unknown": 5
}
data["smoking_numeric"] = data["smoking_history"].map(smoking_mapping)

# Step 3: Select features and target
print("Preparing features and target...")
X = data[["age", "bmi", "blood_glucose_level", "smoking_numeric"]]  # Add smoking_numeric
y = data["diabetes"]  # Target column

# Step 4: Split the data into training and testing sets
print("Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train the model
print("Training the model...")
model = RandomForestClassifier(random_state=42)  # You can adjust hyperparameters here
model.fit(X_train, y_train)

# Step 6: Evaluate the model
print("Evaluating the model...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# Step 7: Save the trained model to a file
print("Saving the model...")
joblib.dump(model, "diabetes_model.pkl")
print("Model saved successfully as 'diabetes_model.pkl'")
