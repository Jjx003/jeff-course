"""Chapter 4: the autodiff engine built in the chapter, verbatim, as one module.
Imported by the other ch04_*.py figure scripts so that every figure is
computed with exactly the code the reader sees (listings concatenated in
the order a reader would put them in one file). Run directly, it performs a
self-test (the chapter's worked examples and finite-difference checks) and
draws no figure."""
import math

class Value:
    """A scalar that remembers how it was computed."""
    def __init__(self, data, parents=(), op=''):
        self.data = data          # the number itself
        self.grad = 0.0           # dL/d(this node)
        self._parents = parents   # its inputs
        self._op = op             # op that made it
        self._backward = lambda: None  # pushes grad back

    def __repr__(self):
        d, g = self.data, self.grad
        return f"Value({d:.4g}, grad={g:.4g})"


    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(other)       # e.g. v + 2
        out = Value(self.data + other.data,
                    (self, other), '+')
        def _backward():           # local derivs: 1, 1
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(other)       # e.g. v * 2
        out = Value(self.data * other.data,
                    (self, other), '*')
        def _backward():    # local derivs: other, self
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):      # k: a plain number
        out = Value(self.data ** k, (self,), f'**{k}')
        def _backward():
            self.grad += k * self.data**(k-1) * out.grad
        out._backward = _backward
        return out


    def exp(self):
        out = Value(math.exp(self.data), (self,), 'exp')
        def _backward():                 # (e^u)' = e^u
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), 'log')
        def _backward():                 # (ln u)' = 1/u
            self.grad += out.grad / self.data
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')
        def _backward():           # tanh' = 1 - tanh^2
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out


    def relu(self):
        out = Value(max(self.data, 0.0), (self,), 'relu')
        def _backward():               # slope is 1 or 0
            self.grad += (self.data > 0) * out.grad
        out._backward = _backward
        return out


    def __neg__(self):         return self * -1
    def __sub__(self, o):      return self + (-o)
    def __truediv__(self, o):  return self * o**-1
    def __radd__(self, o):     return self + o     # 2+v
    def __rmul__(self, o):     return self * o     # 2*v
    def __rsub__(self, o):     return (-self) + o  # 2-v
    def __rtruediv__(self, o): return self**-1 * o # 2/v


    def backward(self):
        # 1. Order the nodes: each after all its parents.
        order, visited = [], set()
        def visit(v):
            if v not in visited:
                visited.add(v)
                for p in v._parents:
                    visit(p)
                order.append(v)   # after all its parents
        visit(self)
        # 2. Seed dL/dL = 1, then sweep from the end.
        self.grad = 1.0
        for v in reversed(order):
            v._backward()


import random

class Neuron:
    def __init__(self, n_in, act=True):
        std = n_in ** -0.5
        self.w = [Value(random.gauss(0, std))
                  for _ in range(n_in)]
        self.b = Value(0.0)
        self.act = act                  # apply tanh?
    def __call__(self, x):      # x: numbers or Values
        a = sum((wi * xi for wi, xi in zip(self.w, x)),
                self.b)
        return a.tanh() if self.act else a
    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, n_in, n_out, act=True):
        self.neurons = [Neuron(n_in, act)
                        for _ in range(n_out)]
    def __call__(self, x):
        return [n(x) for n in self.neurons]
    def parameters(self):
        return [p for n in self.neurons
                for p in n.parameters()]


class MLP:
    def __init__(self, sizes):        # e.g. [2, 8, 8, 1]
        n = len(sizes) - 1    # no tanh on the last layer
        self.layers = [Layer(sizes[i], sizes[i + 1],
                             act=i < n - 1)
                       for i in range(n)]
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    def parameters(self):
        return [p for l in self.layers
                for p in l.parameters()]


import numpy as np


def sum_to(g, shape):
    """Sum g over broadcast axes, down to `shape`."""
    while g.ndim > len(shape):  # axes added in front
        g = g.sum(axis=0)
    for i, n in enumerate(shape):  # stretched from 1
        if n == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Tensor(Value):          # inherits backward() as is
    def __init__(self, data, parents=(), op=''):
        data = np.asarray(data, dtype=float)
        super().__init__(data, parents, op)
        self.grad = np.zeros_like(self.data)

    def __matmul__(self, other):           # Y = X @ W
        out = Tensor(self.data @ other.data,
                     (self, other), '@')
        def _backward():
            # X_bar = Y_bar W^T   and   W_bar = X^T Y_bar
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def __add__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data + other.data,
                     (self, other), '+')
        def _backward():
            g = out.grad
            self.grad += sum_to(g, self.data.shape)
            other.grad += sum_to(g, other.data.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):           # elementwise
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data * other.data,
                     (self, other), '*')
        def _backward():
            gs = other.data * out.grad
            go = self.data * out.grad
            self.grad += sum_to(gs, self.data.shape)
            other.grad += sum_to(go, other.data.shape)
        out._backward = _backward
        return out

    def _unary(self, value, slope, op):  # slope() = f'
        out = Tensor(value, (self,), op)
        def _backward():
            self.grad += slope() * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        return self._unary(t, lambda: 1 - t**2, 'tanh')
    def exp(self):
        e = np.exp(self.data)
        return self._unary(e, lambda: e, 'exp')
    def log(self):
        x = self.data
        return self._unary(np.log(x), lambda: 1/x, 'log')

    def mean(self):
        out = Tensor(self.data.mean(), (self,), 'mean')
        def _backward():
            g = out.grad / self.data.size    # 1/n each
            self.grad += g * np.ones_like(self.data)
        out._backward = _backward
        return out


if __name__ == "__main__":
    sigmoid = lambda a: 1 / (1 + (-a).exp())
    w1, w2, w3 = Value(0.5), Value(-1.0), Value(2.0)
    loss = 0.5 * (w3 * sigmoid(w2 * sigmoid(w1 * 1.0)) - 1.0) ** 2
    loss.backward()
    assert abs(w1.grad - 0.0322) < 1e-4 and abs(w2.grad + 0.0853) < 1e-4 and abs(w3.grad + 0.1053) < 1e-4
    x, y = Value(2.0), Value(3.0); u = x * y; v = u + x; L = v * u; L.backward()
    assert (x.grad, y.grad) == (48.0, 28.0)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5, 3)); Y = (rng.uniform(size=(5, 1)) > 0.5) * 1.0
    W1 = Tensor(rng.normal(size=(3, 4))); b1 = Tensor(np.full((1, 4), 0.1)); W2 = Tensor(rng.normal(size=(4, 1)))
    def f():
        S = (Tensor(X) @ W1 + b1).tanh() @ W2
        return ((1 + S.exp()).log() - Tensor(Y) * S).mean()
    f().backward()
    for P in (W1, b1, W2):
        for i in np.ndindex(P.data.shape):
            o = P.data[i]; P.data[i] = o + 1e-6; lp = f().data; P.data[i] = o - 1e-6; lm_ = f().data; P.data[i] = o
            assert abs((lp - lm_) / 2e-6 - P.grad[i]) < 1e-8
    print("ch04_engine self-test passed")
