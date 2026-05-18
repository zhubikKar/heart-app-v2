from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import warnings
from sklearn.exceptions import InconsistentVersionWarning
import os

# Игнорируем предупреждения о версиях scikit-learn
warnings.simplefilter("ignore", InconsistentVersionWarning)

app = Flask(__name__)
CORS(app)  # Разрешает запросы из браузера и других источников

# ==================== ЗАГРУЗКА МОДЕЛЕЙ ====================
# Полная модель (13 признаков)
full_model = joblib.load('best_model.pkl')
full_scaler = joblib.load('scaler.pkl')

# Упрощённая модель (6 признаков)
simple_model = joblib.load('simple_model.pkl')
simple_scaler = joblib.load('simple_scaler.pkl')

# ==================== СПИСКИ ПРИЗНАКОВ ====================
# Полный список (13 признаков) - порядок должен совпадать с обучением
FULL_FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

# Упрощённый список (6 доступных признаков)
SIMPLE_FEATURES = ['thalach', 'cp', 'age', 'trestbps', 'exang', 'sex']

# ==================== ЭНДПОИНТ ДЛЯ ПОЛНОЙ МОДЕЛИ ====================
@app.route('/predict', methods=['POST'])
def predict_full():
    try:
        # Получаем JSON с данными от приложения
        data = request.get_json()

        # Проверяем, что все признаки переданы
        for feature in FULL_FEATURES:
            if feature not in data:
                return jsonify({'error': f'Missing feature: {feature}'}), 400

        # Извлекаем значения в правильном порядке
        input_data = [float(data[f]) for f in FULL_FEATURES]
        
        # Преобразуем в numpy массив и масштабируем
        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = full_scaler.transform(input_array)

        # Предсказываем вероятность (класс 1 – болен)
        proba = full_model.predict_proba(input_scaled)[0, 1]
        # Определяем бинарный класс (порог 0.5)
        prediction = int(proba >= 0.5)

        return jsonify({
            'probability': float(proba),
            'prediction': prediction,
            'risk': 'high' if prediction == 1 else 'low',
            'model_type': 'full'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==================== ЭНДПОИНТ ДЛЯ УПРОЩЁННОЙ МОДЕЛИ ====================
@app.route('/predict_simple', methods=['POST'])
def predict_simple():
    try:
        # Получаем JSON с данными от приложения
        data = request.get_json()

        # Проверяем, что все признаки переданы
        for feature in SIMPLE_FEATURES:
            if feature not in data:
                return jsonify({'error': f'Missing feature: {feature}'}), 400

        # Извлекаем значения в правильном порядке
        input_data = [float(data[f]) for f in SIMPLE_FEATURES]

        # Преобразуем в numpy массив и масштабируем
        input_array = np.array(input_data).reshape(1, -1)
        input_scaled = simple_scaler.transform(input_array)

        # Предсказываем вероятность (класс 1 – болен)
        proba = simple_model.predict_proba(input_scaled)[0, 1]
        # Определяем бинарный класс (порог 0.5)
        prediction = int(proba >= 0.5)

        return jsonify({
            'probability': float(proba),
            'prediction': prediction,
            'risk': 'high' if prediction == 1 else 'low',
            'model_type': 'simple'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ==================== ГЛАВНАЯ СТРАНИЦА ====================
@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': 'Heart Disease Risk API is running',
        'status': 'ok',
        'endpoints': {
            '/predict': 'POST - полная модель (13 признаков)',
            '/predict_simple': 'POST - упрощённая модель (6 признаков)'
        },
        'features': {
            'full': FULL_FEATURES,
            'simple': SIMPLE_FEATURES
        }
    })

# ==================== ЗАПУСК ====================
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)


