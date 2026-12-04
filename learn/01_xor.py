"""Phase 1, exercise 1: a neural network that learns XOR, with every gradient written by hand.

XOR: the output is 1 when exactly one input is 1. A single neuron can't learn it (no straight line separates
the 1s from the 0s), but two layers can. Run it:  python learn/01_xor.py

Then break it on purpose and see what happens (one change at a time):
  - lr = 5.0 or lr = 0.01        (too big: the loss jumps around; too small: it barely moves)
  - H = 1 or H = 2               (too few neurons: may never solve it)
  - random.seed(1), (2), (3)...  (different starting weights: sometimes it gets stuck)
  - replace tanh with a straight line, h = z  (no activation: XOR becomes impossible. Why?)
"""
import math
import random

random.seed(0)

# The data: four examples, each [inputs], target.
data = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]

H = 4      # neurons in the hidden layer
lr = 0.5   # learning rate: how big each nudge is

# The network's "knowledge": just numbers, random at first.
w1 = [[random.uniform(-1, 1) for _ in range(2)] for _ in range(H)]  # input -> hidden weights
b1 = [0.0] * H                                                      # hidden biases
w2 = [random.uniform(-1, 1) for _ in range(H)]                      # hidden -> output weights
b2 = 0.0                                                            # output bias


def sigmoid(z):
    """Squashes any number into 0..1, so the output reads as a probability."""
    return 1 / (1 + math.exp(-z))


def forward(x):
    """Inputs -> hidden layer (tanh) -> output (sigmoid). Returns the hidden values too; backprop needs them."""
    h = [math.tanh(w1[j][0] * x[0] + w1[j][1] * x[1] + b1[j]) for j in range(H)]
    y = sigmoid(sum(w2[j] * h[j] for j in range(H)) + b2)
    return h, y


for step in range(5001):
    loss = 0.0
    for x, target in data:
        # 1. Forward: make a guess.
        h, y = forward(x)

        # 2. Loss: how wrong? Squared error.
        loss += (y - target) ** 2

        # 3. Backward: the chain rule, from the loss back to every weight.
        #    d(loss)/dy = 2(y - target);  d(sigmoid)/dz = y(1 - y)  ->  dy is the gradient at the output's input.
        dy = 2 * (y - target) * y * (1 - y)
        for j in range(H):
            # d(tanh)/dz = 1 - tanh^2. Gradient flowing into hidden neuron j:
            dh = dy * w2[j] * (1 - h[j] ** 2)
            # 4. Update: nudge each weight against its gradient (downhill).
            w2[j] -= lr * dy * h[j]
            w1[j][0] -= lr * dh * x[0]
            w1[j][1] -= lr * dh * x[1]
            b1[j] -= lr * dh
        b2 -= lr * dy

    if step % 1000 == 0:
        print(f"step {step:5d}  loss {loss:.4f}")

print()
for x, target in data:
    print(x, "->", f"{forward(x)[1]:.3f}", "  want", target)
