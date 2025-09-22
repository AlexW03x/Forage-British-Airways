import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns 

def main(): 
    #read csv file provided
    csv = "customer_booking.csv"
    
    data = pd.read_csv(csv, encoding="ISO-8859-1") #read from data file provided
    
    #sort routes by creating top 20 places as there are too many unique values for classification
    top_routes = data["route"].value_counts().nlargest(20).index #array of top 20
    data["route"] = data["route"].where(data["route"].isin(top_routes), "Other") #if not in context of top routes, change to "Other"
    
    #simplification of booking values too maintain origins of top 20
    top_origins = data["booking_origin"].value_counts().nlargest(20).index
    data["booking_origin"] = data["booking_origin"].where(data["booking_origin"].isin(top_origins), "Other") #same process as before
    
    # Feature and Labelling 
    X = data.drop("booking_complete", axis=1) #find column booking complete on axis 1
    y = data["booking_complete"] #target for when data complete for classification
    
    #Identify categorical and numerical columns
    categorical_columns = X.select_dtypes(include=["object"]).columns #these are our columns with text
    numerical_columns = X.select_dtypes(include=["int64", "float64"]).columns #these are our columns with numbers
    
    # One-Hot encoding categorical features 
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_encoded_categorical = pd.DataFrame(encoder.fit_transform(X[categorical_columns]))
    X_encoded_categorical.columns = encoder.get_feature_names_out(categorical_columns)
    
    # Combine numerical features and encoded categorical features
    X_processed = pd.concat([X[numerical_columns].reset_index(drop=True), 
                             X_encoded_categorical.reset_index(drop=True)], axis=1)
    
    # Data splitting and training into different sets
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    # Using random forest classification method
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    
    #Prediction phase
    y_prediction = model.predict(X_test)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"""
            Cross-Validation Score: {cv_scores}\n
            Average CV Score: {cv_scores.mean():.4f}
          """)
    
    # Evaluation Metrics
    accuracy = accuracy_score(y_test, y_prediction)
    print(f"\nAccuracy of Test Set: {accuracy:.4f}")
    
    print(f"\nClassification Report: {classification_report(y_test, y_prediction)}")
    
    print(f"\nConfusion Matrix: {confusion_matrix(y_test, y_prediction)}")
    
    #Feature Importances
    importances = model.feature_importances_
    feature_names = X_processed.columns
    feature_importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    feature_importance_df = feature_importance_df.sort_values(by="importance", ascending=False)
    
    # Plotting our figures
    plt.figure(figsize=(12, 8))
    sns.barplot(x="importance", y="feature", data=feature_importance_df.head(20))
    plt.title("Top 20 Features Importances for Booking Completion")
    plt.xlabel("Importance")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig("feature_importances.png")
    
    
if __name__ == "__main__":
    main()