import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
# Note: Ensure 'customer_booking.csv' is in the same directory.
df = pd.read_csv('customer_booking.csv', encoding='ISO-8859-1')

# --- 1. Data Exploration and Preparation ---

# The 'route' column has too many unique values for one-hot encoding directly.
# Let's keep the top 20 routes and group the rest as 'Other'.
top_routes = df['route'].value_counts().nlargest(20).index
df['route'] = df['route'].where(df['route'].isin(top_routes), 'Other')

# The 'booking_origin' also has many unique values.
# Let's keep the top 20 origins and group the rest.
top_origins = df['booking_origin'].value_counts().nlargest(20).index
df['booking_origin'] = df['booking_origin'].where(df['booking_origin'].isin(top_origins), 'Other')

# Define features (X) and target (y)
X = df.drop('booking_complete', axis=1)
y = df['booking_complete']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

# One-Hot Encode categorical features
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_encoded_categorical = pd.DataFrame(encoder.fit_transform(X[categorical_cols]))
X_encoded_categorical.columns = encoder.get_feature_names_out(categorical_cols)

# Combine numerical features and encoded categorical features
X_processed = pd.concat([X[numerical_cols].reset_index(drop=True), X_encoded_categorical.reset_index(drop=True)], axis=1)


# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

# --- 2. Train the Machine Learning Model ---

# Initialize and train the RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# --- 3. Evaluate the Model ---

# Make predictions
y_pred = model.predict(X_test)

# Cross-validation
cv_scores = cross_val_score(model, X_train, y_train, cv=5)
print(f"\nCross-Validation Scores: {cv_scores}")
print(f"Average CV Score: {cv_scores.mean():.4f}")


# Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Set Accuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --- 4. Feature Importance Visualization ---

# Get feature importances
importances = model.feature_importances_
feature_names = X_processed.columns
feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)

# Plot the top 20 feature importances
plt.figure(figsize=(12, 8))
sns.barplot(x='importance', y='feature', data=feature_importance_df.head(20))
plt.title('Top 20 Feature Importances for Booking Completion')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('feature_importances.png')