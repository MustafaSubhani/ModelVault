import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Load the dataset
dataset = pd.read_csv("C:\\Users\\Mustafa\\Desktop\\train.csv")

# Check for missing values
dataset.fillna(method='ffill', inplace=True)  # Example method for handling missing values

# Encode categorical variables
encoder = LabelEncoder()
cat_columns = ['SubscriptionType', 'PaymentMethod', 'PaperlessBilling', 'ContentType',
               'MultiDeviceAccess', 'DeviceRegistered', 'Gender', 'ParentalControl', 'SubtitlesEnabled']
for col in cat_columns:
    dataset[col + '_en'] = encoder.fit_transform(dataset[col])

# Define features (X) and target variable (y)
X = dataset[['AccountAge', 'MonthlyCharges', 'TotalCharges', 'ViewingHoursPerWeek', 
             'AverageViewingDuration', 'ContentDownloadsPerMonth', 'UserRating', 
             'SupportTicketsPerMonth', 'WatchlistSize', 
             'SubscriptionType_en', 'PaymentMethod_en', 'PaperlessBilling_en', 
             'ContentType_en', 'MultiDeviceAccess_en', 'DeviceRegistered_en', 
             'Gender_en', 'ParentalControl_en', 'SubtitlesEnabled_en']]
y = dataset['Churn']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize Logistic Regression model
log_reg = LogisticRegression()

# Fit the model on the training data
log_reg.fit(X_train, y_train)

# Predictions on the test set
y_pred = log_reg.predict_proba(X_test)[:, 1]  # Probabilities of class 1 (Churn)

# Convert predicted probabilities to binary predictions using a threshold of 0.5
y_pred_binary = (y_pred >= 0.5).astype(int)

# Compute accuracy
accuracy = accuracy_score(y_test, y_pred_binary)
print("Accuracy:", accuracy)

# Plot confusion matrix
conf_matrix = confusion_matrix(y_test, y_pred_binary)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Plot accuracy over different thresholds
thresholds = np.arange(0.1, 1.0, 0.1)
accuracy_scores = []

# Compute accuracy for different thresholds
for threshold in thresholds:
    y_pred_binary = (y_pred >= threshold).astype(int)
    accuracy = accuracy_score(y_test, y_pred_binary)
    accuracy_scores.append(accuracy)

# Plot accuracy over different thresholds
plt.plot(thresholds, accuracy_scores, marker='o')
plt.xlabel('Threshold')
plt.ylabel('Accuracy')
plt.title('Accuracy over Thresholds')
plt.grid(True)
plt.show()
