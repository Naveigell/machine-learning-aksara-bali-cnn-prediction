import os
import io
import base64
import torch
import numpy as np
from flask import Flask, render_template_string, request, jsonify
from PIL import Image
from torchvision import transforms, models
from torch import nn

app = Flask(__name__)

# Configuration
MODEL_PATH = 'models/finetuning.pth'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# Load classes from training data
from torchvision import datasets
transform_temp = transforms.Compose([transforms.Resize((224, 224)), transforms.Grayscale(num_output_channels=3), transforms.ToTensor()])
train_dataset = datasets.ImageFolder('data/structured/train', transform=transform_temp)
CLASSES = train_dataset.classes

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load model
def load_model():
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        len(CLASSES)
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()
print(f"Model loaded on {DEVICE}")

# HTML template
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Aksara Bali Classification</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            padding: 40px;
            max-width: 600px;
            width: 100%;
        }
        h1 {
            text-align: center;
            color: #333;
            margin-bottom: 30px;
            font-size: 28px;
        }
        .canvas-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 20px;
        }
        canvas {
            border: 3px solid #667eea;
            border-radius: 10px;
            cursor: crosshair;
            background: white;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        .buttons {
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
            justify-content: center;
        }
        button {
            padding: 12px 30px;
            font-size: 16px;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-weight: 600;
        }
        .predict-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
        }
        .clear-btn {
            background: #f44336;
            color: white;
        }
        .clear-btn:hover {
            background: #da190b;
            transform: translateY(-2px);
        }
        .result {
            margin-top: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
            text-align: center;
            min-height: 80px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
        }
        .result-label {
            font-size: 14px;
            color: #666;
            margin-bottom: 8px;
        }
        .result-value {
            font-size: 24px;
            font-weight: bold;
            color: #667eea;
        }
        .confidence {
            font-size: 14px;
            color: #888;
            margin-top: 5px;
        }
        .loading {
            display: none;
            color: #667eea;
            font-weight: 600;
        }
        .brush-size {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-top: 10px;
        }
        .brush-size label {
            font-size: 14px;
            color: #666;
        }
        .brush-size input {
            width: 100px;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>Aksara Bali Classification</h1>
        <div class="canvas-container">
            <canvas id="canvas" width="280" height="280"></canvas>
            <div class="brush-size">
                <label for="brushSize">Brush Size:</label>
                <input type="range" id="brushSize" min="1" max="20" value="5">
            </div>
            <div class="buttons">
                <button class="predict-btn" onclick="predict()">Predict</button>
                <button class="clear-btn" onclick="clearCanvas()">Clear</button>
            </div>
            <div class="result">
                <div class="loading" id="loading">Predicting...</div>
                <img id="previewImage" style="display: none; width: 100px; height: 100px; border: 2px solid #667eea; border-radius: 8px; margin-bottom: 10px;">
                <div class="result-label">Prediction:</div>
                <div class="result-value" id="result">Draw a character</div>
                <div class="confidence" id="confidence"></div>
            </div>
        </div>
    </div>

    <script>
        const canvas = document.getElementById('canvas');
        const ctx = canvas.getContext('2d');
        let isDrawing = false;
        let lastX = 0;
        let lastY = 0;

        // Set canvas background to white
        ctx.fillStyle = 'white';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        canvas.addEventListener('mousedown', startDrawing);
        canvas.addEventListener('mousemove', draw);
        canvas.addEventListener('mouseup', stopDrawing);
        canvas.addEventListener('mouseout', stopDrawing);

        // Touch support
        canvas.addEventListener('touchstart', handleTouchStart);
        canvas.addEventListener('touchmove', handleTouchMove);
        canvas.addEventListener('touchend', stopDrawing);

        function handleTouchStart(e) {
            e.preventDefault();
            const touch = e.touches[0];
            const rect = canvas.getBoundingClientRect();
            lastX = touch.clientX - rect.left;
            lastY = touch.clientY - rect.top;
            isDrawing = true;
        }

        function handleTouchMove(e) {
            e.preventDefault();
            if (!isDrawing) return;
            const touch = e.touches[0];
            const rect = canvas.getBoundingClientRect();
            const x = touch.clientX - rect.left;
            const y = touch.clientY - rect.top;
            drawLine(lastX, lastY, x, y);
            lastX = x;
            lastY = y;
        }

        function startDrawing(e) {
            isDrawing = true;
            [lastX, lastY] = [e.offsetX, e.offsetY];
        }

        function draw(e) {
            if (!isDrawing) return;
            drawLine(lastX, lastY, e.offsetX, e.offsetY);
            [lastX, lastY] = [e.offsetX, e.offsetY];
        }

        function drawLine(x1, y1, x2, y2) {
            const brushSize = document.getElementById('brushSize').value;
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.strokeStyle = 'black';
            ctx.lineWidth = brushSize;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.stroke();
        }

        function stopDrawing() {
            isDrawing = false;
        }

        function clearCanvas() {
            ctx.fillStyle = 'white';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            document.getElementById('result').textContent = 'Draw a character';
            document.getElementById('confidence').textContent = '';
            document.getElementById('previewImage').style.display = 'none';
        }

        async function predict() {
            const loading = document.getElementById('loading');
            const result = document.getElementById('result');
            const confidence = document.getElementById('confidence');
            const previewImage = document.getElementById('previewImage');
            
            loading.style.display = 'block';
            result.textContent = '';
            confidence.textContent = '';
            previewImage.style.display = 'none';

            const imageData = canvas.toDataURL('image/png');
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ image: imageData })
                });
                
                const data = await response.json();
                
                loading.style.display = 'none';
                if (data.sample_image) {
                    previewImage.src = data.sample_image;
                    previewImage.style.display = 'block';
                }
                result.textContent = data.prediction;
                confidence.textContent = `Confidence: ${(data.confidence * 100).toFixed(2)}%`;
            } catch (error) {
                loading.style.display = 'none';
                result.textContent = 'Error predicting';
                console.error('Error:', error);
            }
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    image_data = data['image']
    
    # Remove the data URL prefix
    image_data = image_data.split(',')[1]
    image_bytes = base64.b64decode(image_data)
    
    # Convert to PIL Image
    image = Image.open(io.BytesIO(image_bytes))
    
    # Apply transform
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
    prediction = CLASSES[predicted.item()]
    confidence_value = confidence.item()
    
    # Get a sample image from the predicted class
    class_path = os.path.join('data/structured/train', prediction)
    if os.path.exists(class_path):
        sample_images = os.listdir(class_path)
        if sample_images:
            sample_image_path = os.path.join(class_path, sample_images[0])
            with open(sample_image_path, 'rb') as f:
                sample_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                sample_image_data = f'data:image/jpeg;base64,{sample_image_base64}'
        else:
            sample_image_data = None
    else:
        sample_image_data = None
    
    return jsonify({
        'prediction': prediction,
        'confidence': confidence_value,
        'sample_image': sample_image_data
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
