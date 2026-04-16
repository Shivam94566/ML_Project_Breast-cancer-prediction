import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle

# Load dataset
df = pd.read_csv('data/data.csv')

# Drop unnecessary column
if 'id' in df.columns:
    df.drop(['id'], axis=1, inplace=True)

# Convert diagnosis (M=1, B=0)
df['diagnosis'] = df['diagnosis'].map({'M':1, 'B':0})

# 🔥 USE ONLY 3 FEATURES
X = df[['radius_mean', 'texture_mean', 'perimeter_mean']]
y = df['diagnosis']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)    #data split 80 train 20 percent train

# Model //model learns patterns , which is cancer or which is not cancer
model = RandomForestClassifier()  # create model , collection of many decision trees , give accuracy and avoids overfitting
model.fit(X_train, y_train)

# Save  // because we dont need train this model again again therefore we use python app.py
pickle.dump(model, open('model/model.pkl', 'wb'))
pickle.dump(scaler, open('model/scaler.pkl', 'wb'))

print("✅ Model trained successfully with 3 features!")