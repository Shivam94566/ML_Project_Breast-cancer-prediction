from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open('model/model.pkl', 'rb')) 
scaler = pickle.load(open('model/scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Convert input (handle comma also)
        features = [float(x.replace(',', '.')) for x in request.form.values()]
        
        final_features = scaler.transform([features])
        prediction = model.predict(final_features)

        result = "Malignant (Cancer)" if prediction[0] == 1 else "Benign (Safe)"

        return render_template('index.html', prediction_text=result)

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)
