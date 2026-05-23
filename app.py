from flask import Flask, request, render_template_string
import numpy as np
from keras.models import load_model
from PIL import Image, ImageOps

app = Flask(__name__)

# Load trained model
model = load_model('model/mnist_digit_recognition_model.h5')

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>MNIST Digit Recognition</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            background: #f4f4f4;
            text-align: center;
            padding: 50px;
        }

        .container {
            background: white;
            width: 500px;
            margin: auto;
            padding: 30px;
            border-radius: 15px;
            box-shadow: 0px 0px 15px rgba(0,0,0,0.2);
        }

        h1 {
            color: #333;
        }

        input[type=file] {
            margin: 20px 0;
        }

        button {
            padding: 10px 20px;
            border: none;
            background: #007bff;
            color: white;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
        }

        button:hover {
            background: #0056b3;
        }

        .result {
            margin-top: 20px;
            font-size: 22px;
            color: green;
            font-weight: bold;
        }

        img {
            margin-top: 20px;
            width: 150px;
            border-radius: 10px;
        }
    </style>
</head>
<body>

<div class="container">
    <h1>MNIST Digit Recognition</h1>
    <p>Upload a handwritten digit image (0-9)</p>

    <form method="POST" enctype="multipart/form-data">
        <input type="file" name="file" required>
        <br>
        <button type="submit">Predict Digit</button>
    </form>

    {% if prediction is not none %}
        <div class="result">
            Predicted Digit: {{ prediction }}
        </div>
    {% endif %}
</div>

</body>
</html>
'''


def preprocess_image(image):
    # Convert image to grayscale
    image = image.convert('L')

    # Invert colors
    image = ImageOps.invert(image)

    # Resize image
    image = image.resize((28, 28))

    # Convert to numpy array
    image = np.array(image)

    # Normalize image
    image = image / 255.0

    # Reshape for CNN
    image = image.reshape(1, 28, 28, 1)

    return image


@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None

    if request.method == 'POST':
        file = request.files['file']

        if file:
            image = Image.open(file)
            processed_image = preprocess_image(image)

            # Predict digit
            prediction = np.argmax(model.predict(processed_image), axis=1)[0]

    return render_template_string(HTML_TEMPLATE, prediction=prediction)


if __name__ == '__main__':
    app.run(debug=True)
