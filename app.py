from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import json
import numpy as np
import os

app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return render_template('index.html')

# Load the model and required files
model = joblib.load('models/best_model.pkl')
scaler = joblib.load('models/scaler.pkl')

# Load feature information
with open('models/feature_info.json', 'r') as f:
    feature_info = json.load(f)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        if not data:
            return jsonify({
                'error': 'No data provided',
                'status': 'error'
            }), 400
        
        # Extract features in the correct order
        features = feature_info['features']
        
        # Validate all required features are present
        missing_features = [f for f in features if f not in data]
        if missing_features:
            return jsonify({
                'error': f'Missing required features: {", ".join(missing_features)}',
                'status': 'error'
            }), 400
            
        try:
            input_data = np.array([[float(data[feature]) for feature in features]])
        except ValueError as ve:
            return jsonify({
                'error': 'Invalid input: All features must be numeric values',
                'status': 'error'
            }), 400
        
        # Scale the input data
        scaled_input = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(scaled_input)[0]
        
        return jsonify({
            'prediction': round(float(prediction), 2),
            'status': 'success'
        })
    except Exception as e:
        app.logger.error(f'Prediction error: {str(e)}')
        return jsonify({
            'error': 'An error occurred while making the prediction. Please try again.',
            'status': 'error'
        }), 500

@app.route('/api/features', methods=['GET'])
def get_features():
    return jsonify(feature_info)

if __name__ == '__main__':
    app.run(debug=True, port=5000)