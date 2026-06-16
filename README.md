# DCGAN for MNIST Digit Generation

This project implements an **Unconditional Deep Convolutional Generative Adversarial Network (DCGAN)** to generate handwritten digits using the classic **MNIST** dataset. It demonstrates the power of generative models in creating realistic synthetic data (the generator produces random digits, not user-specified ones).

## 🚀 Project Overview
The goal of this project is to train two neural networks—a **Generator** and a **Discriminator**—in a competitive setting. The generator learns to create realistic images of digits, while the discriminator learns to distinguish between real images from the dataset and fake ones produced by the generator.

## 🛠️ Tech Stack
* **Framework:** TensorFlow / Keras
* **Architecture:** Convolutional Neural Networks (CNN)
* **Dataset:** MNIST (60,000 grayscale images of digits 0-9)
* **Optimization:** Adam Optimizer
* **Demo App:** Streamlit

## 🏗️ Model Architecture

### Generator
The generator takes a random noise vector (latent space) and transforms it into a 28x28 grayscale image. As an **unconditional** model, it produces random handwritten digits (meaning you cannot prompt it for a specific digit).
* **Input:** Latent vector of size 100.
* **Layers:** Dense layer → multiple **Conv2DTranspose** (Deconvolution) layers.
* **Normalization:** Batch Normalization to stabilize training.
* **Activation:** LeakyReLU for hidden layers, **Tanh** for the output layer.

### Discriminator
The discriminator is a binary classifier that determines if a given image is real or fake.
* **Input:** 28x28x1 image.
* **Layers:** **Conv2D** layers with strided convolutions.
* **Activation:** LeakyReLU for hidden layers, **Sigmoid** for the final output.
* **Regularization:** Dropout layers to prevent the discriminator from overpowering the generator.

## 📁 Project Structure
```
DCGAN-mnist-dataset/
├── gans.ipynb              # Training notebook (model building + training loop)
├── app.py                  # Streamlit app for interactive image generation
├── generator.weights.h5    # Pre-trained generator weights
├── requirements.txt        # Python dependencies
├── .gitignore
└── README.md
```

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/ziadalaa7/DCGAN-mnist-dataset.git
cd DCGAN-mnist-dataset
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model (optional)
Open `gans.ipynb` in Jupyter Notebook and run all cells. The training loop will train the DCGAN and save the generator weights.

### 4. Run the Streamlit app
```bash
streamlit run app.py
```
The app lets you generate handwritten digit images interactively using the trained generator.

## 📊 Results
After training, the generator produces realistic handwritten digits:

![Generated Samples](results/generated_samples.png)

| Epoch | Generator Loss | Discriminator Loss |
|-------|---------------|--------------------|
| Early | ~0.71 | ~1.39 |
| Mid   | ~0.57 | ~1.07 |
| Late  | ~0.58 | ~0.92 |

The losses show the typical GAN training behavior—both networks reach a competitive equilibrium where the generator produces increasingly convincing samples.

## 🎯 Key Features
- **Custom Training Loop** with `tf.GradientTape` for fine-grained control
- **Interactive Demo** via Streamlit to generate images on the fly
- **Pre-trained Weights** included for instant use without retraining

## 📄 License
This project is open source and available under the [MIT License](LICENSE).
