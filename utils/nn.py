"""
Lightweight Neural Network in Pure NumPy
==========================================
Provides MLP layers with forward + backward pass (Adam optimiser).
Used by all three algorithm families: QMIX, MADDPG, MAPPO.
"""

import numpy as np


class Adam:
    """Adam optimiser (Kingma & Ba, 2015)."""
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0

    def update(self, params, grads):
        self.t += 1
        updated = {}
        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key])
                self.v[key] = np.zeros_like(params[key])
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key]**2
            m_hat = self.m[key] / (1 - self.beta1**self.t)
            v_hat = self.v[key] / (1 - self.beta2**self.t)
            updated[key] = params[key] - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return updated


def relu(x):
    return np.maximum(0, x)

def relu_grad(x):
    return (x > 0).astype(np.float32)

def tanh(x):
    return np.tanh(x)

def tanh_grad(x):
    return 1 - np.tanh(x)**2

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


class MLP:
    """
    Multi-layer perceptron with configurable hidden layers.
    Supports forward pass and gradient-based updates via Adam.

    Parameters
    ----------
    input_dim  : input feature size
    hidden_dims: list of hidden layer sizes
    output_dim : output size
    activation : 'relu' or 'tanh'
    output_act : 'none', 'tanh', or 'softmax'
    lr         : learning rate
    seed       : RNG seed for weight init
    """

    def __init__(self, input_dim, hidden_dims, output_dim,
                 activation='relu', output_act='none',
                 lr=1e-3, seed=0):
        self.activation = activation
        self.output_act = output_act
        self.rng = np.random.default_rng(seed)
        self.opt = Adam(lr=lr)

        # Build layer sizes
        dims = [input_dim] + list(hidden_dims) + [output_dim]
        self.params = {}
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i])  # He init
            self.params[f'W{i}'] = (self.rng.normal(0, scale,
                                    (dims[i], dims[i+1])).astype(np.float32))
            self.params[f'b{i}'] = np.zeros(dims[i+1], dtype=np.float32)
        self.n_layers = len(dims) - 1
        self._cache = {}   # for backprop

    def forward(self, x, store=True):
        """
        x : (batch, input_dim) float32
        Returns output of shape (batch, output_dim)
        """
        x = np.atleast_2d(x).astype(np.float32)
        if store:
            self._cache = {'a0': x}

        h = x
        for i in range(self.n_layers):
            z = h @ self.params[f'W{i}'] + self.params[f'b{i}']
            if i < self.n_layers - 1:
                # Hidden activation
                if self.activation == 'relu':
                    h = relu(z)
                else:
                    h = tanh(z)
                if store:
                    self._cache[f'z{i}'] = z
                    self._cache[f'a{i+1}'] = h
            else:
                # Output activation
                if self.output_act == 'tanh':
                    h = tanh(z)
                elif self.output_act == 'softmax':
                    h = softmax(z)
                else:
                    h = z
                if store:
                    self._cache[f'z{i}'] = z
                    self._cache[f'a{i+1}'] = h
        return h

    def backward(self, grad_out):
        """
        grad_out : gradient of loss w.r.t. network output, shape (batch, output_dim)
        Returns param gradients dict.
        """
        grads = {}
        delta = grad_out.astype(np.float32)
        batch = delta.shape[0]

        for i in reversed(range(self.n_layers)):
            z = self._cache[f'z{i}']
            a_in = self._cache[f'a{i}']

            # Output layer activation gradient
            if i == self.n_layers - 1:
                if self.output_act == 'tanh':
                    delta = delta * tanh_grad(z)
                elif self.output_act == 'softmax':
                    pass  # assume cross-entropy: delta already correct
                # else linear: delta unchanged

            # Gradients for W and b
            grads[f'W{i}'] = (a_in.T @ delta) / batch
            grads[f'b{i}'] = delta.mean(axis=0)

            # Propagate delta to previous layer
            if i > 0:
                delta = delta @ self.params[f'W{i}'].T
                z_prev = self._cache[f'z{i-1}']
                if self.activation == 'relu':
                    delta = delta * relu_grad(z_prev)
                else:
                    delta = delta * tanh_grad(z_prev)

        return grads

    def update(self, grads):
        self.params = self.opt.update(self.params, grads)

    def copy_weights_from(self, other):
        """Hard-copy weights from another MLP (target network update)."""
        for key in self.params:
            self.params[key] = other.params[key].copy()

    def soft_update_from(self, other, tau=0.01):
        """Polyak averaging: θ_target ← τ·θ + (1-τ)·θ_target."""
        for key in self.params:
            self.params[key] = (tau * other.params[key]
                                + (1 - tau) * self.params[key])

    def predict(self, x):
        """Inference-only forward (no cache stored)."""
        return self.forward(x, store=False)
