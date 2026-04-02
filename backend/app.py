from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml_model.recommendation import (
    get_recommendations,
    predict_price,
    compare_cars,
    get_all_cars,
    get_car_names,
)

app = Flask(__name__)
CORS(app)


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'message': 'AI Car Recommendation API is running'})


@app.route('/api/recommend', methods=['POST'])
def recommend():
    data = request.get_json()
    try:
        budget       = float(data.get('budget', 1000000))
        fuel_type    = data.get('fuel_type', 'Petrol')
        transmission = data.get('transmission', 'Manual')
        body_type    = data.get('body_type', 'SUV')
        seats        = int(data.get('seats', 5))

        results = get_recommendations(budget, fuel_type, transmission, body_type, seats)
        return jsonify({'success': True, 'recommendations': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/predict-price', methods=['POST'])
def predict_price_route():
    data = request.get_json()
    try:
        fuel_type    = data.get('fuel_type', 'Petrol')
        transmission = data.get('transmission', 'Manual')
        body_type    = data.get('body_type', 'Sedan')
        mileage      = float(data.get('mileage', 18.0))
        seats        = int(data.get('seats', 5))
        engine       = int(data.get('engine', 1500))

        price = predict_price(fuel_type, transmission, body_type, mileage, seats, engine)
        return jsonify({'success': True, 'predicted_price': price})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/compare', methods=['POST'])
def compare():
    data = request.get_json()
    try:
        car1 = data.get('car1', '')
        car2 = data.get('car2', '')
        result = compare_cars(car1, car2)
        return jsonify({'success': True, 'comparison': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/cars', methods=['GET'])
def cars():
    try:
        all_cars = get_all_cars()
        return jsonify({'success': True, 'cars': all_cars})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/car-names', methods=['GET'])
def car_names():
    try:
        names = get_car_names()
        return jsonify({'success': True, 'names': names})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    """Simple AI chatbot for car queries."""
    data = request.get_json()
    message = data.get('message', '').lower()

    # Parse intent from message
    budget = None
    body_type = 'Any'
    fuel_type = 'Any'

    # Budget extraction
    import re
    lakh_match = re.search(r'(\d+)\s*lakh', message)
    if lakh_match:
        budget = int(lakh_match.group(1)) * 100000

    # Body type detection
    for bt in ['suv', 'sedan', 'hatchback', 'mpv']:
        if bt in message:
            body_type = bt.title()
            break

    # Fuel type detection
    for ft in ['electric', 'diesel', 'petrol', 'cng']:
        if ft in message:
            fuel_type = ft.title()
            break

    if budget:
        recs = get_recommendations(budget, fuel_type, 'Any', body_type, 5)
        car_list = ', '.join([r['car_name'] for r in recs[:3]])
        reply = f"Based on your query, here are some great options: {car_list}. Would you like detailed recommendations?"
    elif 'compare' in message:
        reply = "Use the Car Comparison Tool above to compare two cars side by side with full specs!"
    elif 'best' in message and 'mileage' in message:
        reply = "For best mileage, consider Maruti Wagon R CNG (33.54 km/kg), Maruti Alto K10 (24.9 kmpl), or Maruti Swift (23.2 kmpl)."
    elif 'electric' in message:
        reply = "Top EVs in India: Tata Nexon EV (₹15L), MG ZS EV (₹22L), Hyundai Ioniq 5 (₹46L), Kia EV6 (₹60L). Which budget suits you?"
    else:
        reply = "Hi! I can help you find the perfect car. Try asking: 'Best SUV under 15 lakh?' or 'Recommend electric cars' or 'Best mileage car'."

    return jsonify({'success': True, 'reply': reply, 'recommendations': recs if budget else []})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
