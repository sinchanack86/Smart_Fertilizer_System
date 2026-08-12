import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
file_path = 'fertilizer_recommendation.csv'
df = pd.read_csv(file_path)

# Print columns
print(df.columns)

print(df['Crop Type'].unique())
print(df['Soil Type'].unique())

# Label encoding
soil_encoder = LabelEncoder()
crop_encoder = LabelEncoder()

# Encode categorical columns
df['Soil Type'] = soil_encoder.fit_transform(df['Soil Type'])
df['Crop Type'] = crop_encoder.fit_transform(df['Crop Type'])

# Features and target
X = df[['Temparature', 'Humidity ', 'Moisture',
        'Soil Type', 'Crop Type',
        'Nitrogen', 'Potassium', 'Phosphorous']]

y = df['Fertilizer Name']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)
print(f'Accuracy: {accuracy}')

# Save model
joblib.dump(model, 'fertilizer_model.pkl')
joblib.dump(soil_encoder, 'label_encoder_soil.pkl')
joblib.dump(crop_encoder, 'label_encoder_crop.pkl')

print('Model saved successfully!')