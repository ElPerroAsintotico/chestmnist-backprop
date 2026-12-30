# From backpropagation to chest X-rays

*BSc Mathematics dissertation · Universidad Complutense de Madrid · 2025*

If a classifier gets an X-ray wrong, how much should the first filter change? I spent the first three chapters of my dissertation working towards that question. I started with the perceptron, derived backpropagation and then studied what changes when the same weight is reused across an image.

![Squared loss against weight. The neuron at minus four has a larger error but a shallower slope than the neuron at minus one.](loss.png)

## Why the larger error can produce the smaller update

Take one input $x=1$, bias $b=0$ and target $y=1$. The output is $a=\sigma(w)$ and the loss is $L=(a-1)^2/2$. The chain rule gives

$$
\frac{dL}{dw}=\frac{dL}{da}\frac{da}{dw}=(a-1)a(1-a).
$$

At $w=-4$ the prediction is close to zero. The sigmoid is almost flat, so even a large error gives a small gradient. At $w=-1$ the first update is about eight times larger. In a deeper network several small derivatives can multiply together.

```sh
python3 descent.py
```

The script prints five steps from each starting point using a learning rate of 4. [The test](test_thesis.py) checks the analytical gradient against central differences.

## What changes in a convolution?

A filter weight contributes to many outputs. Its gradient adds up the contributions from every position where the filter was applied. Padding and stride determine which positions are visited. Pooling changes the spatial resolution passed to the next layer.

[network.py](network.py) rebuilds the architecture in the appendix. A grayscale 128 × 128 input goes through five residual blocks, with channel counts from 32 to 512. When the channel count changes, a 1 × 1 projection makes the shortcut compatible with the main path. Global average pooling and a dense head produce four scores.

```sh
# Optional architecture check, Python 3.12 in a fresh virtual environment
python -m pip install -r requirements.txt
KERAS_BACKEND=torch python network.py
```

This runs Keras with a PyTorch backend on a blank input and fresh weights. It checks the output shape without downloading images. I used TensorFlow/Keras, Adam and sparse categorical cross-entropy in the dissertation.

## Reading the experiment

I selected cardiomegaly, pneumothorax, pleural effusion and mass from [ChestMNIST](https://medmnist.com/). Two choices limit what the results can tell us:

1. Reducing the label vector with `argmax` and using softmax forced a single outcome. Findings can coexist.
2. The same split influenced early stopping and the final evaluation. The reported accuracy therefore describes validation performance.

In a repeat experiment I’d keep the multi-label targets and set aside an untouched test split. No patient images or trained weights are distributed here.
