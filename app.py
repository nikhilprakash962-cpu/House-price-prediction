from flask import Flask, render_template, request, jsonify
import pickle
import json
import numpy as np

app = Flask(__name__)
app.jinja_env.globals.update(enumerate=enumerate)

# Load model and metrics
with open('model.pkl', 'rb') as f:
    payload = pickle.load(f)

# model.pkl is saved as a dict: {'model': ..., 'scaler': ..., 'features': ...}
if isinstance(payload, dict):
    model   = payload['model']
    scaler  = payload.get('scaler', None)
    top_features = payload.get('features', None)
else:
    model   = payload
    scaler  = None
    top_features = None

with open('metrics.json', 'r') as f:
    metrics = json.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    try:
        overall_qual = float(data.get('OverallQual', 5))
        gr_liv_area  = float(data.get('GrLivArea', 1500))
        total_sf     = float(data.get('TotalSF', 2000))
        garage_cars  = float(data.get('GarageCars', 2))
        total_bsmt   = float(data.get('TotalBsmtSF', 800))
        year_built   = float(data.get('YearBuilt', 2000))
        total_bath   = float(data.get('TotalBath', 2))
        lot_area     = float(data.get('LotArea', 8000))
        house_age    = 2024 - year_built
        remod_age    = house_age  # simplified

        features = [[overall_qual, gr_liv_area, total_sf, garage_cars,
                     total_bsmt, house_age, total_bath, lot_area,
                     year_built, remod_age]]

        prediction = model.predict(features)[0]
        return jsonify({'price': round(prediction, 0), 'success': True})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False})

@app.route('/teacher')
def teacher():
    return render_template('teacher.html', metrics=metrics)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
@app.route('/viz_data')
def viz_data():
    try:
        data = {
            "features": [
                "OverallQual",
                "GrLivArea",
                "TotalSF",
                "GarageCars",
                "TotalBsmtSF",
                "HouseAge",
                "TotalBath",
                "LotArea"
            ],
            "importance": [0.32, 0.27, 0.18, 0.08, 0.06, 0.04, 0.03, 0.02],
            "metrics": metrics
        }
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)})