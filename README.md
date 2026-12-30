# From backpropagation to chest X-rays

**[Read the dissertation (PDF, Spanish, 51 pages)](TFG.pdf)** · [Download PDF](https://raw.githubusercontent.com/ElPerroAsintotico/chestmnist-backprop/main/TFG.pdf)

*Detección de enfermedades de tórax mediante técnicas de Deep Learning*

Rodrigo Díaz Muñoz · BSc Mathematics · Universidad Complutense de Madrid · 1 July 2025

If a classifier gets an X-ray wrong, how much should the first filter change? I started with a perceptron, derived backpropagation and then worked out what changes when the same weight is reused across an image. The medical experiment gave me a second question: which findings did the model keep confusing?

| Where to start in the PDF | What you can check here |
| --- | --- |
| pp. 9–21 · Activations, the chain rule and optimisation | [Trace a single weight](descent.py) |
| pp. 22–31 · Convolutions, pooling and training | [Check the residual network](network.py) |
| pp. 32–46 · ChestMNIST, training curves and evaluation | [Recalculate Figure 5.5](figure55.py) |
| pp. 47–50 · TensorFlow/Keras appendix | Compare the input, output and validation split with the account below |

The PDF is the original document. The runnable examples and the notes on evaluation are later additions.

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

## What did the first model get wrong?

The first small CNN often chose pleural effusion for images assigned to other classes. Increasing the number of filters gave the model more capacity, but the improvement on the training set did not carry over consistently. I added L2 regularisation, dropout and image augmentation. Figure 5.4 shows why I monitored both losses: the training curve falls quite steadily while the validation curve spikes several times.

The appendix loads [ChestMNIST](https://medmnist.com/) at 128 × 128, divides intensities by 255, caps the training sample at 2,000 images per selected class and augments batches of 64. The learning rate halves after four epochs without a validation loss improvement. Early stopping restores the weights with the best validation accuracy after ten epochs without improvement.

## What can I recover from the published counts?

```sh
python3 figure55.py
```

I transcribed Figure 5.5 on page 43 in the order printed on its axes. Read across a row to see where a reference label went. Read down a column to see what the model grouped together.

| Reference ↓ / Prediction → | Cardiomegaly | Pneumothorax | Pleural effusion | Mass | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cardiomegaly | **364** | 19 | 108 | 11 | 72.51% |
| Pneumothorax | 29 | **317** | 139 | 54 | 58.81% |
| Pleural effusion | 116 | 234 | **1,354** | 128 | 73.91% |
| Mass | 38 | 142 | 170 | **307** | 46.73% |

The diagonal accounts for **2,342 of 3,530 images (66.35%)**. For mass, recall is 307/657. Precision has the same numerator but a different denominator: the model chose mass 500 times, so precision is 307/500. Among the 350 missed mass labels, 170 were assigned to pleural effusion.

The class totals on page 38 and the metrics on page 44 do not all agree with this figure. For example, page 44 reports mass recall of 0.473, while the figure gives 0.467. I cannot resolve the difference from aggregate results alone. The table above uses only the figure. The reported one-vs-rest ROC AUC of 0.845 also needs the underlying class scores to verify; a confusion matrix records only the final choices.

## What I would change

Where the prose and the code differ, I follow the implementation in the appendix:

1. **Targets.** `argmax` picks the first maximum across 14 annotations before filtering. A film with both cardiomegaly and effusion can lose the second label. The four-way softmax then forces one answer. I would keep the binary annotations, train one sigmoid output per finding and evaluate each separately.
2. **Model selection.** The split named `test` supplied both `validation_data` and `evaluate`. It influenced the learning rate and the checkpoint. I would reserve a patient-disjoint test set before fitting and use a separate validation set for those decisions.

These are validation results from a coursework experiment. They do not establish clinical performance. The PDF includes the original dataset illustrations; the repository contains no dataset export, patient records or trained weights.
