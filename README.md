# Boston House Price Prediction App

This application provides a web interface for predicting house prices in Boston using a trained machine learning model.

## Setup

1. Install the required packages:
```bash
pip install flask flask-cors numpy pandas scikit-learn joblib
```

2. Make sure you have the following model files in the `models` directory:
- `best_model.pkl`: The trained machine learning model
- `scaler.pkl`: The fitted StandardScaler
- `feature_info.json`: Feature information and descriptions

3. Run the Flask application:
```bash
python app.py
```

4. Open your web browser and navigate to `http://localhost:5000` to use the application.

## Project Structure

- `app.py`: Flask application serving the API endpoints
- `static/`: Static files (CSS, JavaScript)
  - `style.css`: Styles for the web interface
  - `script.js`: Frontend JavaScript code
- `templates/`: HTML templates
  - `index.html`: Main page template
- `models/`: Model files
  - `best_model.pkl`: Trained machine learning model
  - `scaler.pkl`: Fitted feature scaler
  - `feature_info.json`: Feature information
- `data_preparation.py`: Script for preparing the training data
- `model_training.py`: Script for training the model

## API Endpoints

### GET /api/features
Returns the list of features and their descriptions required for prediction.

### POST /api/predict
Accepts feature values and returns a price prediction.

Request body example:
```json
{
    "crim": 0.00632,
    "zn": 18.0,
    "indus": 2.31,
    "chas": 0,
    "nox": 0.538,
    "rm": 6.575,
    "age": 65.2,
    "dis": 4.09,
    "rad": 1,
    "tax": 296,
    "ptratio": 15.3,
    "black": 396.9,
    "lstat": 4.98
}
```

Response example:
```json
{
    "prediction": 24.00,
    "status": "success"
}
```

## Features

- User-friendly web interface
- Real-time price predictions
- Responsive design
- Input validation
- Error handling
- Feature descriptions and tooltips
- Formatted price output

## Technologies Used

- Backend: Python, Flask
- Frontend: HTML5, CSS3, JavaScript
- Machine Learning: scikit-learn
- Data Processing: pandas, numpy