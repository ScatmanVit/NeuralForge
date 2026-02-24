<a name="top"></a>
<div align="center">

# NeuralForge

<b>A neural network built from scratch.</b>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-97%25-brightgreen?style=for-the-badge)

</div>

Most people use neural networks without understanding what happens inside them. This project is the opposite of that.

NeuralForge is a handwritten digit classifier trained on MNIST — written line by line to understand every step: how data flows through layers, how loss is calculated, how backpropagation adjusts weights, and how a model that knows nothing becomes one that's right 97% of the time.

---

## How it works

A grayscale 28×28 image enters the network as 784 numbers. Three fully connected layers progressively compress that information — 784 → 128 → 64 → 10 — until the final output represents the model's confidence for each digit (0–9). The highest value wins.

During training, the model sees 60,000 handwritten digits in batches of 64. After each batch, it measures how wrong it was (CrossEntropyLoss), traces that error back through the network (backpropagation), and nudges every weight slightly in the right direction (Adam optimizer). After 5 epochs, it's seen every training image 5 times and learned to generalize.

Then comes the real test: 10,000 images it has never seen. **97%+ accuracy.**

```
Input       Hidden 1    Hidden 2    Output
 784   →      128    →    64    →    10
        ReLU        ReLU
```

---

## Quickstart

```bash
git clone https://github.com/your-username/NeuralForge.git
cd NeuralForge
```

Install dependencies. If you're on a standard machine:

```bash
pip install torch torchvision matplotlib
```

If the download fails or your connection is unstable, install in two steps — this fetches a smaller CPU-only build of PyTorch and avoids timeout errors:

```bash
pip install matplotlib
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Then run:

```bash
python main.py
```

MNIST downloads automatically on first run. Training takes ~2 minutes on CPU. The trained model is saved to `model.pth` — subsequent runs load it and continue from where it left off.

---

## Project structure

```
NeuralForge/
├── main.py        # Everything: data loading, model definition, training, evaluation
└── model.pth      # Trained weights (auto-generated, not tracked in git)
└── data/              # This folder is generated when you run the code for the first time.
```

---

## Training output

```
Model loaded.
Epoch 1/5 - Loss: 0.0430
Epoch 2/5 - Loss: 0.0396
Epoch 3/5 - Loss: 0.0388
Epoch 4/5 - Loss: 0.0064
Epoch 5/5 - Loss: 0.0392
Accuracy: 97.86%
Model saved.
```

---

## What I Learned

- How a neural network learns through backpropagation
- What loss is and why it decreases during training
- The difference between training and test sets
- How to save and load a trained model with PyTorch


<br>
<div align="center">

<a href="#top">↑ back to top</a>

</div>