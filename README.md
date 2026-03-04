# 🏠 AI House Price Predictor — Full ML Demonstration System

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install flask scikit-learn pandas numpy
```

### Step 2 — Train the model (do this ONCE)
```bash
python train_model.py
```
This creates `model.pkl` and `metrics.json`

### Step 3 — Start the Flask app
```bash
python app.py
```

### Step 4 — Open in browser
- **Main UI:** http://localhost:5000
- **Teacher Mode:** http://localhost:5000/teacher

---

## 📁 Project Structure
```
house_price_app/
├── app.py              ← Flask backend
├── train_model.py      ← ML training script
├── train.csv           ← Kaggle dataset (1460 rows)
├── model.pkl           ← Trained model (auto-generated)
├── metrics.json        ← Accuracy + graphs data (auto-generated)
├── requirements.txt
└── templates/
    ├── index.html      ← Main prediction UI
    └── teacher.html    ← Teacher Mode dashboard
```

## 🎯 Model Performance
- **Algorithm:** Random Forest Regressor (200 trees)
- **Accuracy:** 88.02% (R² Score)
- **MAE:** ~$18,800
- **Features used:** 10 most important features

## 🎓 Teacher Mode Features
- Full ML pipeline walkthrough
- Data cleaning steps explained
- Feature engineering details
- Feature Importance bar chart
- Correlation heatmap
- Actual vs Predicted graph
- Full code snippets
