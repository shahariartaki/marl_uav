"""
Bidirectional LSTM (BiLSTM) in Pure NumPy
==========================================
Implements a BiLSTM cell and sequence encoder for use as a
memory-augmented policy network in MARL agents.

Architecture:
  Forward LSTM  : processes obs sequence t=0..T left-to-right
  Backward LSTM : processes obs sequence t=T..0 right-to-left
  Output        : concatenation of forward + backward hidden states
                  → fed into a linear head for Q-values or action means

Why BiLSTM for UAV MARL:
  - UAV observations are temporally correlated (position at t depends on t-1)
  - Partial observability: BiLSTM can integrate past context that a feedforward
    MLP cannot access
  - Backward pass captures future-context within the obs window (recurrent over
    a fixed-length history buffer, not true future)
  - Comparison to MLP isolates the benefit of temporal memory

Reference:
  Schuster & Paliwal (1997). "Bidirectional recurrent neural networks."
  IEEE Transactions on Signal Processing, 45(11), 2673-2681.
"""

import numpy as np


# ── LSTM gate functions ────────────────────────────────────────────────

def sigmoid(x):
    return np.where(x >= 0,
                    1 / (1 + np.exp(-np.clip(x, -500, 500))),
                    np.exp(np.clip(x, -500, 500)) /
                    (1 + np.exp(np.clip(x, -500, 500))))

def tanh(x):
    return np.tanh(np.clip(x, -10, 10))


# ── Single LSTM Cell ───────────────────────────────────────────────────

class LSTMCell:
    """
    One-directional LSTM cell.

    Parameters
    ----------
    input_dim  : size of input at each timestep
    hidden_dim : size of hidden state h and cell state c
    lr         : learning rate (Adam)
    seed       : RNG seed
    """

    def __init__(self, input_dim, hidden_dim, lr=1e-3, seed=0):
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.lr         = lr
        rng = np.random.default_rng(seed)

        # Combined weight matrix: [W_i | W_f | W_g | W_o] for input
        # Shape: (input_dim + hidden_dim, 4 * hidden_dim)
        scale = np.sqrt(2.0 / (input_dim + hidden_dim))
        self.W  = rng.normal(0, scale,
                             (input_dim + hidden_dim,
                              4 * hidden_dim)).astype(np.float32)
        self.b  = np.zeros(4 * hidden_dim, dtype=np.float32)

        # Adam state
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.t  = 0

    def forward_sequence(self, X):
        """
        X : (batch, T, input_dim)
        Returns:
          H : (batch, T, hidden_dim)   all hidden states
          C : (batch, T, hidden_dim)   all cell states
          cache : list of per-step cache dicts (for backprop)
        """
        B, T, _ = X.shape
        H = np.zeros((B, T, self.hidden_dim), dtype=np.float32)
        C = np.zeros((B, T, self.hidden_dim), dtype=np.float32)
        cache = []

        h = np.zeros((B, self.hidden_dim), dtype=np.float32)
        c = np.zeros((B, self.hidden_dim), dtype=np.float32)

        for t in range(T):
            x_t = X[:, t, :]                           # (B, input_dim)
            xh  = np.concatenate([x_t, h], axis=1)    # (B, input+hidden)
            gates = xh @ self.W + self.b               # (B, 4*hidden)

            H_dim = self.hidden_dim
            i_gate = sigmoid(gates[:, :H_dim])         # input gate
            f_gate = sigmoid(gates[:, H_dim:2*H_dim])  # forget gate
            g_gate = tanh(gates[:, 2*H_dim:3*H_dim])   # cell gate
            o_gate = sigmoid(gates[:, 3*H_dim:])       # output gate

            c_new = f_gate * c + i_gate * g_gate
            h_new = o_gate * tanh(c_new)

            cache.append({
                'x_t': x_t, 'h_prev': h, 'c_prev': c,
                'i': i_gate, 'f': f_gate,
                'g': g_gate, 'o': o_gate,
                'c_new': c_new, 'h_new': h_new, 'xh': xh
            })

            H[:, t, :] = h_new
            C[:, t, :] = c_new
            h, c = h_new, c_new

        return H, C, cache

    def backward_sequence(self, dH, cache):
        """
        dH    : (B, T, hidden_dim) gradient of loss w.r.t. H
        cache : list from forward_sequence
        Returns dW, db (parameter gradients)
        """
        B, T, H_dim = dH.shape
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)

        dh_next = np.zeros((B, H_dim), dtype=np.float32)
        dc_next = np.zeros((B, H_dim), dtype=np.float32)

        for t in reversed(range(T)):
            step = cache[t]
            dh = dH[:, t, :] + dh_next

            o = step['o']; c_new = step['c_new']
            tanh_c = tanh(c_new)
            do = dh * tanh_c
            dc = dh * o * (1 - tanh_c**2) + dc_next

            i = step['i']; f = step['f']; g = step['g']
            c_prev = step['c_prev']

            di = dc * step['g']
            df = dc * c_prev
            dg = dc * step['i']
            dc_prev = dc * step['f']

            # Gate gradients through activations
            di_pre = di * i * (1 - i)
            df_pre = df * f * (1 - f)
            dg_pre = dg * (1 - g**2)
            do_pre = do * o * (1 - o)

            d_gates = np.concatenate(
                [di_pre, df_pre, dg_pre, do_pre], axis=1
            )  # (B, 4*H_dim)

            xh = step['xh']
            dW += (xh.T @ d_gates) / B
            db += d_gates.mean(axis=0)

            dxh = d_gates @ self.W.T
            dh_next = dxh[:, self.input_dim:]
            dc_next = dc_prev

        return dW, db

    def update(self, dW, db):
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.t += 1
        self.mW = beta1*self.mW + (1-beta1)*dW
        self.vW = beta2*self.vW + (1-beta2)*dW**2
        self.mb = beta1*self.mb + (1-beta1)*db
        self.vb = beta2*self.vb + (1-beta2)*db**2

        mW_hat = self.mW / (1 - beta1**self.t)
        vW_hat = self.vW / (1 - beta2**self.t)
        mb_hat = self.mb / (1 - beta1**self.t)
        vb_hat = self.vb / (1 - beta2**self.t)

        self.W -= self.lr * mW_hat / (np.sqrt(vW_hat) + eps)
        self.b -= self.lr * mb_hat / (np.sqrt(vb_hat) + eps)

    def soft_update_from(self, other, tau=0.01):
        self.W = tau*other.W + (1-tau)*self.W
        self.b = tau*other.b + (1-tau)*self.b

    def copy_weights_from(self, other):
        self.W = other.W.copy()
        self.b = other.b.copy()


# ── BiLSTM Encoder ────────────────────────────────────────────────────

class BiLSTM:
    """
    Bidirectional LSTM encoder.

    Takes a history buffer of observations and produces a
    context vector by concatenating forward and backward
    final hidden states.

    Parameters
    ----------
    input_dim   : observation feature size
    hidden_dim  : LSTM hidden size (output = 2 * hidden_dim)
    output_dim  : final linear projection size
    history_len : number of timesteps in the history buffer (T)
    lr          : learning rate
    seed        : RNG seed
    """

    def __init__(self, input_dim, hidden_dim, output_dim,
                 history_len=8, lr=5e-4, seed=0):
        self.input_dim   = input_dim
        self.hidden_dim  = hidden_dim
        self.output_dim  = output_dim
        self.history_len = history_len
        self.lr          = lr

        self.fwd = LSTMCell(input_dim, hidden_dim, lr=lr, seed=seed)
        self.bwd = LSTMCell(input_dim, hidden_dim, lr=lr, seed=seed+1)

        # Linear projection: 2*hidden_dim → output_dim
        scale = np.sqrt(2.0 / (2*hidden_dim))
        rng = np.random.default_rng(seed+2)
        self.W_out = rng.normal(0, scale,
                                (2*hidden_dim, output_dim)).astype(np.float32)
        self.b_out = np.zeros(output_dim, dtype=np.float32)

        # Adam for output projection
        self.mWo = np.zeros_like(self.W_out)
        self.vWo = np.zeros_like(self.W_out)
        self.mbo = np.zeros_like(self.b_out)
        self.vbo = np.zeros_like(self.b_out)
        self.t   = 0

        # Target network copies
        self._fwd_target = LSTMCell(input_dim, hidden_dim, lr=lr, seed=seed+10)
        self._bwd_target = LSTMCell(input_dim, hidden_dim, lr=lr, seed=seed+11)
        self._fwd_target.copy_weights_from(self.fwd)
        self._bwd_target.copy_weights_from(self.bwd)
        self.W_out_target = self.W_out.copy()
        self.b_out_target = self.b_out.copy()

    def encode(self, X, use_target=False):
        """
        X : (batch, T, input_dim)  history buffer
        Returns context : (batch, output_dim)
        """
        X = np.atleast_3d(X).astype(np.float32)
        if X.ndim == 2:
            X = X[np.newaxis]

        fwd_cell = self._fwd_target if use_target else self.fwd
        bwd_cell = self._bwd_target if use_target else self.bwd
        W_out    = self.W_out_target if use_target else self.W_out
        b_out    = self.b_out_target if use_target else self.b_out

        H_fwd, _, _    = fwd_cell.forward_sequence(X)
        H_bwd, _, _    = bwd_cell.forward_sequence(X[:, ::-1, :])

        # Take last hidden states (most context-rich)
        h_fwd = H_fwd[:, -1, :]   # (B, hidden_dim)
        h_bwd = H_bwd[:, -1, :]   # (B, hidden_dim)

        bi_h  = np.concatenate([h_fwd, h_bwd], axis=1)  # (B, 2*hidden_dim)
        out   = np.tanh(bi_h @ W_out + b_out)            # (B, output_dim)
        return out

    def encode_with_cache(self, X):
        """Forward pass storing cache for backward."""
        X = np.atleast_3d(X).astype(np.float32)

        H_fwd, _, cache_fwd = self.fwd.forward_sequence(X)
        H_bwd, _, cache_bwd = self.bwd.forward_sequence(X[:, ::-1, :])

        h_fwd = H_fwd[:, -1, :]
        h_bwd = H_bwd[:, -1, :]
        bi_h  = np.concatenate([h_fwd, h_bwd], axis=1)

        pre_act = bi_h @ self.W_out + self.b_out
        out     = np.tanh(pre_act)

        self._cache = {
            'X': X, 'bi_h': bi_h, 'pre_act': pre_act,
            'cache_fwd': cache_fwd, 'cache_bwd': cache_bwd,
            'H_fwd': H_fwd, 'H_bwd': H_bwd,
        }
        return out

    def backward(self, d_out):
        """
        d_out : (B, output_dim)
        Returns nothing — updates internal gradients, call update() next.
        """
        B = d_out.shape[0]
        pre_act = self._cache['pre_act']
        d_pre   = d_out * (1 - np.tanh(pre_act)**2)

        # Grad w.r.t. W_out, b_out
        bi_h = self._cache['bi_h']
        dWo  = (bi_h.T @ d_pre) / B
        dbo  = d_pre.mean(axis=0)

        # Grad w.r.t. bi_h
        d_bi_h = d_pre @ self.W_out.T          # (B, 2*hidden_dim)
        d_hfwd = d_bi_h[:, :self.hidden_dim]
        d_hbwd = d_bi_h[:, self.hidden_dim:]

        # Route back through LSTM sequences
        dH_fwd = np.zeros_like(self._cache['H_fwd'])
        dH_bwd = np.zeros_like(self._cache['H_bwd'])
        dH_fwd[:, -1, :] = d_hfwd
        dH_bwd[:, -1, :] = d_hbwd

        dWf, dbf = self.fwd.backward_sequence(dH_fwd, self._cache['cache_fwd'])
        dWb, dbb = self.bwd.backward_sequence(dH_bwd, self._cache['cache_bwd'])

        self._pending_grads = {
            'dWf': dWf, 'dbf': dbf,
            'dWb': dWb, 'dbb': dbb,
            'dWo': dWo, 'dbo': dbo,
        }

    def update(self):
        g = self._pending_grads
        self.fwd.update(g['dWf'], g['dbf'])
        self.bwd.update(g['dWb'], g['dbb'])

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.t += 1
        self.mWo = beta1*self.mWo + (1-beta1)*g['dWo']
        self.vWo = beta2*self.vWo + (1-beta2)*g['dWo']**2
        self.mbo = beta1*self.mbo + (1-beta1)*g['dbo']
        self.vbo = beta2*self.vbo + (1-beta2)*g['dbo']**2

        mWo_hat = self.mWo / (1-beta1**self.t)
        vWo_hat = self.vWo / (1-beta2**self.t)
        mbo_hat = self.mbo / (1-beta1**self.t)
        vbo_hat = self.vbo / (1-beta2**self.t)

        self.W_out -= self.lr * mWo_hat / (np.sqrt(vWo_hat) + eps)
        self.b_out -= self.lr * mbo_hat / (np.sqrt(vbo_hat) + eps)

    def soft_update_targets(self, tau=0.01):
        self._fwd_target.soft_update_from(self.fwd, tau)
        self._bwd_target.soft_update_from(self.bwd, tau)
        self.W_out_target = tau*self.W_out + (1-tau)*self.W_out_target
        self.b_out_target = tau*self.b_out + (1-tau)*self.b_out_target

    def copy_to_targets(self):
        self._fwd_target.copy_weights_from(self.fwd)
        self._bwd_target.copy_weights_from(self.bwd)
        self.W_out_target = self.W_out.copy()
        self.b_out_target = self.b_out.copy()


# ── History Buffer ────────────────────────────────────────────────────

class HistoryBuffer:
    """
    Maintains a rolling history of per-agent observations.
    Used to feed sequences into the BiLSTM encoder.

    Parameters
    ----------
    n_agents    : number of agents
    obs_size    : observation feature size
    history_len : T — number of past steps to keep
    """

    def __init__(self, n_agents, obs_size, history_len=8):
        self.n_agents    = n_agents
        self.obs_size    = obs_size
        self.history_len = history_len
        self.reset()

    def reset(self):
        # (n_agents, history_len, obs_size) — filled with zeros initially
        self.buffer = np.zeros(
            (self.n_agents, self.history_len, self.obs_size),
            dtype=np.float32
        )

    def update(self, obs_list):
        """
        obs_list : list of n_agents observations, each (obs_size,)
        Shifts buffer left and appends new observation at the end.
        """
        obs_arr = np.stack(obs_list).astype(np.float32)  # (n_agents, obs_size)
        self.buffer = np.roll(self.buffer, shift=-1, axis=1)
        self.buffer[:, -1, :] = obs_arr

    def get(self):
        """Returns (n_agents, history_len, obs_size)."""
        return self.buffer.copy()

    def get_agent(self, agent_idx):
        """Returns (1, history_len, obs_size) for a single agent."""
        return self.buffer[agent_idx:agent_idx+1].copy()
