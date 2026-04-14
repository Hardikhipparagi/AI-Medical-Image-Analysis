from flask import Flask, request, jsonify
from src.predict import predict_image

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    file.save("temp.jpg")

    result = predict_image("temp.jpg")
    return jsonify({"Prediction": result})

if __name__ == '__main__':
    app.run(debug=True)