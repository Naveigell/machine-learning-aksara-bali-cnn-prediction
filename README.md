# Aksara Bali Image Classification

A deep learning project for classifying Balinese script (Aksara Bali) characters using convolutional neural networks. This project aims to preserve and digitize traditional Balinese writing through modern machine learning techniques, enabling automatic recognition of Aksara Bali characters from handwritten or printed images.

## 📄 License

This project is licensed under the MIT License - see the details below:

```
MIT License

Copyright (c) 2026 I Putu Yosua Yerikho

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 🤖 Development Attribution

- **Web Interface**: Created with assistance from LLM (Large Language Model)
- **Training Pipeline**: Developed manually without LLM assistance

## 🎨 Design

Modern, responsive web interface with:

![Project Interface Design](templates/interfaces/img.png)

## 📋 Project Overview

This project implements two approaches for Aksara Bali character classification:

1. **Fine-tuning**: Using MobileNetV2 with transfer learning
2. **Feature Extraction**: Using MobileNetV2 for feature extraction combined with SVM classifier

The project includes:
- Data preprocessing and splitting
- Model training and evaluation
- Confusion matrix visualization
- Grad-CAM for model interpretability
- Interactive web interface for real-time prediction

## 📚 Dataset

### Dataset Characteristics

The Aksara Bali dataset used in this project contains:

- **Character Types**: Two main categories of Balinese script:
  - **Aksara Swalalita**: Basic consonant characters
  - **Aksara Wyajana**: Vowel and special characters
- **Image Format**: Grayscale images converted to 3-channel RGB
- **Image Size**: Resized to 224×224 pixels for model input
- **Data Split**: 
  - Training: 70%
  - Validation: 15%
  - Testing: 15%
- **Total Classes**: Multiple character classes representing different Aksara Bali characters

### Dataset Source

The dataset was obtained from [https://www.kaggle.com/datasets/wildanfatahh22/aksara-bali/](https://www.kaggle.com/datasets/wildanfatahh22/aksara-bali/). The dataset contains handwritten/printed Balinese script characters collected for the purpose of preserving and digitizing traditional Balinese writing.

**Note**: If you use this dataset, please ensure proper attribution to the original data collectors and follow any licensing requirements specified by the dataset provider.

## 🛠️ Dependencies

```
tabulate==0.9.0
matplotlib==3.9.4
dotenv==0.9.9
flask==3.0.3
torch==2.8.0
torchvision==0.23.0
tqdm==4.66.1
scikit-learn==1.6.0
grad-cam==1.5.5
```

## 📦 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd AksaraBaliImageClassification
```

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables (optional):
```bash
cp .env.example .env
# Edit .env to configure training parameters
```

## 🚀 Usage

### Training the Model

Run the training script:
```bash
python train.py
```

This will:
- Split data into train/validation/test sets
- Train the fine-tuning model
- Train the feature extraction model
- Generate confusion matrices and training graphs
- Save trained models to `models/` directory

### Running the Web Interface

Start the Flask web server:
```bash
python web.py
```

Open your browser and navigate to `http://localhost:5001`

The web interface allows you to:
- Draw Aksara Bali characters on a canvas
- Get real-time predictions with confidence scores
- View sample images from the predicted class

## 📁 Project Structure

```
AksaraBaliImageClassification/
├── data/
│   ├── aksara/                     # Raw dataset
|   |   └── AKSARA SWALALITA ALL    # The folder should looks like this
|   |   └── AKSARA WYAJANA ALL      # The folder should looks like this
│   └── structured/                 # Split dataset (train/val/test)
├── models/                         # Saved model weights
├── analysis/                       # Training graphs and metrics
├── grad_cam/                       # Grad-CAM visualizations
├── templates/
│   └── interfaces/
│       └── img.png                 # Interface design reference
├── train.py                        # Training script
├── web.py                          # Web interface
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 📊 Model Performance

The project uses MobileNetV2 as the base architecture, chosen for its efficiency and good performance on image classification tasks. Training metrics and confusion matrices are automatically generated and saved in the `analysis/` directory.

## 🔬 Features

- **Transfer Learning**: Fine-tuning pre-trained MobileNetV2 on Aksara Bali dataset
- **Feature Extraction**: Hybrid approach combining CNN features with SVM
- **Model Interpretability**: Grad-CAM visualizations to understand model decisions
- **Interactive Interface**: Real-time drawing and prediction web application
- **Comprehensive Evaluation**: Classification reports and confusion matrices

## 📞 Contact

For questions, suggestions, or contributions, please contact:
- **Email:** yosua.yerikho123@gmail.com  
- **Country:** Indonesia  

## 🙏 Acknowledgments

- MobileNetV2 architecture by Google
- PyTorch and torchvision libraries
- Balinese script dataset contributors

---

**Note**: Make sure to organize your dataset in the `data/aksara/` directory with proper class folders before running the training script.