# 🐱 Cat vs Non-Cat Classifier

A machine learning project that classifies images as cats or non-cats using logistic regression. This project includes both a training notebook and a Streamlit web application for inference.

## 📋 Project Overview

This project implements a binary image classifier trained on the "Cat vs Non-Cat" dataset using logistic regression. The model achieves **99.04%** training accuracy and **70%** test accuracy.

- **Training Framework**: Logistic Regression with Gradient Descent
- **Input Size**: 64×64 RGB images (flattened to 12,288 features)
- **Training Data**: 209 images
- **Test Data**: 50 images
- **Learning Rate**: 0.005
- **Iterations**: 2000

## 📁 Project Structure

```
├── app.py                    # Streamlit web application for inference
├── catvsnoncat.ipynb        # Training notebook with model development
├── model.pkl                 # Trained model parameters (generated after training)
├── train_catvnoncat.h5      # Training dataset (HDF5 format)
├── test_catvnoncat.h5       # Testing dataset (HDF5 format)
└── README.md                 # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- Required packages:
  - `numpy`
  - `matplotlib`
  - `h5py`
  - `pillow`
  - `streamlit`
  - `scikit-learn` (optional, for additional utilities)

### Installation

1. Install required dependencies:
```bash
pip install numpy matplotlib h5py pillow streamlit
```

2. Ensure the dataset files are in the project directory:
   - `train_catvnoncat.h5`
   - `test_catvnoncat.h5`

## 📚 Model Training

### Training Process

The training pipeline is implemented in [catvsnoncat.ipynb](catvsnoncat.ipynb) and consists of the following steps:

1. **Data Loading**: Load training and test data from HDF5 files
2. **Preprocessing**: Flatten 64×64×3 images and normalize pixel values (divide by 255)
3. **Model Initialization**: Initialize weights and bias to zeros
4. **Training Loop**: 
   - Forward propagation using sigmoid activation
   - Compute binary cross-entropy cost
   - Backward propagation to compute gradients (dw, db)
   - Update parameters using gradient descent
5. **Model Evaluation**: Calculate training and test accuracy
6. **Model Serialization**: Save trained parameters to `model.pkl`

### Key Functions

| Function | Purpose |
|----------|---------|
| `sigmoid(z)` | Applies sigmoid activation function |
| `initialize_with_zeros(dim)` | Initializes weight vector and bias |
| `propagate(w,b,X,Y)` | Forward and backward propagation |
| `optimize(w,b,X,Y,num_iterations,learning_rate)` | Gradient descent optimization loop |
| `predict(w,b,X)` | Makes predictions on input data |
| `model(X_train,Y_train,X_test,Y_test,...)` | Complete training pipeline |

### Training Results

**Final Metrics (after 2000 iterations, learning_rate=0.005):**
- Train Accuracy: **99.04%**
- Test Accuracy: **70.00%**

**Cost Evolution:**
- Iteration 0: 0.693147...
- Iteration 1000: 0.210568...
- Iteration 1900: 0.140872...

## 🎯 Web Application

### Running the Streamlit App

Launch the web application:
```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

### Application Features

- **Image Upload**: Support for JPG, JPEG, and PNG formats
- **Real-time Prediction**: Fast inference using trained model
- **Confidence Score**: Displays prediction probability
- **User-friendly Interface**: Clean and intuitive Streamlit UI

### How It Works

1. User uploads an image through the file uploader
2. Image is preprocessed:
   - Converted to RGB color space
   - Resized to 64×64 pixels (matching training size)
   - Normalized (pixel values divided by 255)
   - Flattened to 1D array
3. Model predicts using sigmoid: $A = \sigma(w^T x + b)$
4. Classification rule:
   - If $A > 0.5$: **Cat** (prediction = 1)
   - If $A \leq 0.5$: **Non-Cat** (prediction = 0)
5. Result displayed with confidence percentage

## 🔧 Model Architecture

### Mathematical Foundation

**Sigmoid Activation Function:**
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Cost Function (Binary Cross-Entropy):**
$$J(w,b) = -\frac{1}{m}\sum_{i=1}^{m}[y^{(i)}\log(\hat{y}^{(i)}) + (1-y^{(i)})\log(1-\hat{y}^{(i)})]$$

**Gradient Updates:**
$$\frac{\partial J}{\partial w} = \frac{1}{m}X(A - Y)^T$$
$$\frac{\partial J}{\partial b} = \frac{1}{m}\sum_{i=1}^{m}(a^{(i)} - y^{(i)})$$

**Parameter Updates (Gradient Descent):**
$$w := w - \alpha \frac{\partial J}{\partial w}$$
$$b := b - \alpha \frac{\partial J}{\partial b}$$

Where:
- $m$ = number of training examples
- $\alpha$ = learning rate (0.005)
- $X$ = input features (12,288 × 209)
- $Y$ = true labels
- $A$ = predicted probabilities

## 📊 Dataset Information

### HDF5 File Structure

**train_catvnoncat.h5:**
- `train_set_x`: Training images (209, 64, 64, 3)
- `train_set_y`: Training labels (209,)
- `list_classes`: Class names [b'non-cat', b'cat']

**test_catvnoncat.h5:**
- `test_set_x`: Test images (50, 64, 64, 3)
- `test_set_y`: Test labels (50,)
- `list_classes`: Class names [b'non-cat', b'cat']

## 💾 Model Persistence

The trained model is serialized using Python's `pickle` module and saved as `model.pkl`. The model dictionary contains:

```python
{
    'w': numpy.ndarray,      # Weight vector (12288, 1)
    'b': float,              # Bias term
    'costs': list,           # Cost history during training
    'Y_prediction_test': numpy.ndarray,
    'Y_prediction_train': numpy.ndarray,
    'learning_rate': float,
    'num_iterations': int
}
```

## 🔍 Troubleshooting

### Common Issues

1. **"model.pkl not found"**
   - Solution: Run the training notebook to generate the model file

2. **"Image size mismatch"**
   - The app automatically resizes images to 64×64 pixels matching the training data

3. **Low accuracy on custom images**
   - The model is trained on a specific cat dataset
   - Performance may vary on different image types or qualities

## 📈 Performance Analysis

### Strengths
- Very high training accuracy (99.04%)
- Simple, interpretable logistic regression model
- Fast inference on single images

### Limitations
- Moderate test accuracy (70%) suggests potential overfitting
- Requires exactly 64×64 RGB images
- May struggle with unusual cat poses or backgrounds

### Future Improvements
- Implement data augmentation to reduce overfitting
- Use deeper neural networks (CNN)
- Collect more diverse training data
- Add cross-validation and hyperparameter tuning

## 📝 License

This project is for educational purposes.

## 🤝 Contributing

Feel free to fork, modify, and improve this project!