"""Phase 1, exercise 2: build your own autograd engine.

In 01_xor.py you worked out every gradient by hand. That doesn't scale: a transformer has millions of weights
and dozens of operations. Autograd does it automatically:

  1. Every number is wrapped in a `Value`. Each operation (+, *, tanh...) creates a new Value that remembers
     its inputs (`_prev`) and how to pass a gradient back to them (`_backward`).
     Together they form a graph of the whole calculation.
  2. `loss.backward()` visits that graph from the end to the start and, at each node, applies the chain rule:
         input.grad += (local derivative) * output.grad
     After that, every Value knows how much the loss would change if it were nudged: its `.grad`.

Your job: fill in the five TODOs below, in order. Run this file after each one:  python learn/02_autograd.py
The check at the bottom compares your gradients against numerical ones (nudge each input a tiny bit and see
how much the output moves). When every line says ok, you've written the core of PyTorch, MLX and JAX.

Local derivatives you'll need (out = the operation's result):
    a + b      d/da = 1               d/db = 1
    a * b      d/da = b               d/db = a
    a ** n     d/da = n * a**(n-1)    (n is a plain number)
    tanh(a)    d/da = 1 - out**2
    exp(a)     d/da = out
"""
import math


class Value:
    """A number that remembers how it was computed, so gradients can flow back through it."""

    def __init__(self, data, _prev=(), _op=""):
        self.data = data
        self.grad = 0.0                  # d(final output)/d(this). Filled in by backward().
        self._prev = _prev               # the Values this one was computed from
        self._op = _op                   # e.g. "+", for printing and debugging
        self._backward = lambda: None    # pushes self.grad into the _prev Values' grads

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ------------------------------------------------------------- the five TODOs

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # TODO 1: pass out.grad back to self and other (use +=, not =; a Value can be used twice).
            raise NotImplementedError("TODO 1: __add__ backward")

        out._backward = _backward
        return out

    def __mul__(self, other):
        # TODO 2: like __add__, but for multiplication. Create `out`, then write its _backward.
        raise NotImplementedError("TODO 2: __mul__")

    def __pow__(self, n):
        assert isinstance(n, (int, float)), "only plain-number exponents"
        # TODO 3: create out = self.data ** n and its _backward.
        raise NotImplementedError("TODO 3: __pow__")

    def tanh(self):
        # TODO 4: tanh and exp. Use math.tanh / math.exp for the forward value.
        raise NotImplementedError("TODO 4: tanh")

    def exp(self):
        raise NotImplementedError("TODO 4: exp")

    def backward(self):
        """Fill in .grad for every Value that this one depends on.

        TODO 5:
          a. Build a list of all Values in the graph in topological order: every Value appears after
             all of the Values it was computed from. (Depth-first search: visit the children, then
             append the node. Keep a `visited` set.)
          b. Set self.grad = 1.0  (d(self)/d(self) is 1).
          c. Go through the list in reverse, calling each Value's _backward().
        """
        raise NotImplementedError("TODO 5: backward")

    # ------------------------------------------------------------- free, built on the above

    def __radd__(self, other):       # 2 + v
        return self + other

    def __rmul__(self, other):       # 2 * v
        return self * other

    def __neg__(self):               # -v
        return self * -1

    def __sub__(self, other):        # v - w
        return self + (-other)

    def __rsub__(self, other):       # 2 - v
        return other + (-self)

    def __truediv__(self, other):    # v / w  ==  v * w**-1
        return self * (other ** -1 if isinstance(other, Value) else 1 / other)


# ----------------------------------------------------------------- the check (don't edit)

def f(a, b, c):
    """A small calculation that uses every operation, some Values more than once."""
    d = a * b + c ** 2
    e = (d / 4).tanh() + (a - c).exp() * b
    return e * a + d


def numerical_grad(i, inputs, h=1e-6):
    """Estimate d f / d input i by nudging it up and down: (f(x+h) - f(x-h)) / 2h."""
    up = list(inputs); up[i] += h
    down = list(inputs); down[i] -= h
    as_values = lambda xs: [Value(x) for x in xs]
    return (f(*as_values(up)).data - f(*as_values(down)).data) / (2 * h)


if __name__ == "__main__":
    inputs = [0.8, -1.5, 0.3]
    try:
        values = [Value(x) for x in inputs]
        out = f(*values)
        out.backward()
    except NotImplementedError as e:
        print(f"Not done yet: {e}")
        print("Work through TODOs 1 to 5 in order. The gradient check can only run once all five are done.")
        raise SystemExit(1)

    print(f"f = {out.data:.6f}\n")
    all_ok = True
    for i, (name, v) in enumerate(zip("abc", values)):
        expected = numerical_grad(i, inputs)
        ok = abs(v.grad - expected) < 1e-5
        all_ok &= ok
        print(f"d f/d{name}   yours {v.grad: .6f}   numerical {expected: .6f}   {'ok' if ok else 'WRONG'}")
    print("\nAll gradients match. On to 03_mlp.py." if all_ok else "\nSome gradients are wrong. Check the local derivatives.")
