from flask import Flask, request, jsonify, send_from_directory
import pandas as pd
import joblib
import os

app = Flask(__name__, static_folder='static', static_url_path='')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the saved model and preprocessing objects
model = joblib.load(os.path.join(BASE_DIR, 'flight_delay_model.joblib'))
scaler = joblib.load(os.path.join(BASE_DIR, 'scaler.joblib'))
le_origin = joblib.load(os.path.join(BASE_DIR, 'origin_encoder.joblib'))
le_dest = joblib.load(os.path.join(BASE_DIR, 'dest_encoder.joblib'))
feature_columns = joblib.load(os.path.join(BASE_DIR, 'feature_columns.joblib'))


def prepare_input(flight_dict):
    """Convert raw JSON input into the same format used during training."""
    input_df = pd.DataFrame([flight_dict])

    # Label encode airports (unseen airports become -1)
    input_df['ORIGIN_AIRPORT'] = input_df['ORIGIN_AIRPORT'].apply(
        lambda x: le_origin.transform([x])[0] if x in le_origin.classes_ else -1
    )
    input_df['DESTINATION_AIRPORT'] = input_df['DESTINATION_AIRPORT'].apply(
        lambda x: le_dest.transform([x])[0] if x in le_dest.classes_ else -1
    )

    # One-hot encode airline
    input_df = pd.get_dummies(input_df, columns=['AIRLINE'], prefix='AIRLINE')

    # Add any missing one-hot columns, then reorder to match training columns
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_columns]

    return input_df




@app.route('/', methods=['GET'])
def home():
    # Serves the web page with the form
    return send_from_directory(os.path.join(BASE_DIR, 'static'), 'index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        required_fields = [
            'MONTH', 'DAY', 'DAY_OF_WEEK', 'AIRLINE',
            'ORIGIN_AIRPORT', 'DESTINATION_AIRPORT',
            'DEPARTURE_HOUR', 'SCHEDULED_TIME', 'DISTANCE',
            'DEPARTURE_DELAY', 'TAXI_OUT'
        ]
        missing_fields = [f for f in required_fields if f not in data]
        if missing_fields:
            return jsonify({'error': f'Missing fields: {missing_fields}'}), 400

        input_df = prepare_input(data)
        input_scaled = scaler.transform(input_df)

        prediction = int(model.predict(input_scaled)[0])
        probability = float(model.predict_proba(input_scaled)[0][1])

        return jsonify({
            'prediction': 'Delayed' if prediction == 1 else 'On Time',
            'prediction_probability': round(probability, 4)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)