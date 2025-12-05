# FusionNet CIFAR-100 Pretrained Model

This project uses **FusionNet**, a custom CNN architecture, trained on the **CIFAR-100** dataset with an achieved accuracy of ~60%. The pretrained convolutional weights can be used for **transfer learning** on other datasets like MNIST.

---

## Features

1. **Custom CNN Architecture (FusionNet)**

   * 4 convolutional blocks with Batch Normalization, MaxPooling, and Dropout.
   * Fully connected layers for classification.
   * Pretrained convolutional weights available for transfer learning.

2. **Transfer Learning**

   * Load pretrained CIFAR-100 convolutional weights (`FusionNet_only_conv_weights.h5`).
   * Freeze convolutional layers and train fully connected layers on new datasets.

3. **Evaluation**

   * Compute classification accuracy.
   * Predict class probabilities using softmax.

---

## Project Structure

```
.
├── FusionNet_only_conv_weights.h5   # Pretrained CIFAR-100 convolutional weights
├── fusionnet_mnist_transfer.ipynb   # Jupyter notebook for transfer learning
├── README.md                         # Project documentation
└── requirements.txt                  # Dependencies
```

---

## Dependencies

* Python >= 3.8
* TensorFlow >= 2.15
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

Install dependencies using:

```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn
```

---

## Usage

### Transfer Learning on MNIST

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from fusionnet import FusionNet  # FusionNet function with CIFAR-100 pretrained weights

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Preprocess: normalize, resize to 32x32, convert grayscale to RGB
x_train = tf.image.grayscale_to_rgb(tf.image.resize(tf.expand_dims(x_train / 255.0, -1), [32,32]))
x_test = tf.image.grayscale_to_rgb(tf.image.resize(tf.expand_dims(x_test / 255.0, -1), [32,32]))

# Convert labels to one-hot encoding
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)

# Load pretrained FusionNet convolutional weights
base_model = FusionNet()
base_model.load_weights('FusionNet_only_conv_weights.h5')
base_model.trainable = False  # Freeze convolutional layers

# Build transfer learning model
model = Sequential([
    base_model,
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=10, validation_split=0.1, batch_size=64)
```

---

## Results

* **Pretrained on CIFAR-100**: convolutional weights achieve ~60% accuracy.
* **Transfer Learning on MNIST**: fine-tuning fully connected layers can achieve high accuracy (>99%).

---

## References

* [CIFAR-100 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
* [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
* [TensorFlow Documentation](https://www.tensorflow.org/api_docs)

---

## Author

**Aditya Bhatnagar**

* Email: [adityabhatnagar0403@gmail.com](mailto:adityabhatnagar0403@gmail.com)
* GitHub: [Aditya04012](https://github.com/Aditya04012)


