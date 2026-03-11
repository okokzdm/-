"""
LSTM + Transformer 雷达模式识别模型
纯NumPy实现，支持完整前向/反向传播
"""
import numpy as np


# ══════════════════════════════════════════════════════════════
#  工具函数
# ══════════════════════════════════════════════════════════════
def sigmoid(x):
    return np.where(x >= 0, 1/(1+np.exp(-np.clip(x, -500, 500))),
                    np.exp(np.clip(x, -500, 500))/(1+np.exp(np.clip(x, -500, 500))))

def sigmoid_grad(s): return s * (1 - s)

def tanh_act(x):    return np.tanh(np.clip(x, -20, 20))
def tanh_grad(t):   return 1 - t**2

def relu(x):        return np.maximum(0, x)
def relu_grad(x):   return (x > 0).astype(np.float32)

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-12)

def layer_norm(x, g, b, eps=1e-6):
    mu  = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1,  keepdims=True)
    xn  = (x - mu) / np.sqrt(var + eps)
    return g * xn + b, xn, mu, var

def layer_norm_grad(dy, x, xn, var, g, eps=1e-6):
    D  = x.shape[-1]
    dg = (dy * xn).sum(axis=tuple(range(dy.ndim-1)))
    db = dy.sum(axis=tuple(range(dy.ndim-1)))
    dxn = dy * g
    dvar  = (-0.5 * dxn * xn / (var + eps)).sum(axis=-1, keepdims=True)
    dmu   = (-dxn / np.sqrt(var + eps)).sum(axis=-1, keepdims=True)
    dx    = dxn / np.sqrt(var + eps) + 2*dvar*xn*np.sqrt(var+eps)/D + dmu/D
    return dx, dg, db


# ══════════════════════════════════════════════════════════════
#  Adam 优化器
# ══════════════════════════════════════════════════════════════
class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, clip=5.0):
        self.lr   = lr
        self.b1   = beta1
        self.b2   = beta2
        self.eps  = eps
        self.clip = clip
        self.m    = {}
        self.v    = {}
        self.t    = 0

    def step(self, params: dict, grads: dict):
        self.t += 1
        for k in params:
            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])
            g = np.clip(grads[k], -self.clip, self.clip)
            self.m[k] = self.b1 * self.m[k] + (1-self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1-self.b2) * g**2
            mh = self.m[k] / (1 - self.b1**self.t)
            vh = self.v[k] / (1 - self.b2**self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


# ══════════════════════════════════════════════════════════════
#  LSTM Layer
# ══════════════════════════════════════════════════════════════
class LSTMLayer:
    """
    单层 LSTM
    输入  : (B, T, D_in)
    输出  : (B, T, H)
    """
    def __init__(self, input_size: int, hidden_size: int):
        self.D = input_size
        self.H = hidden_size
        scale  = np.sqrt(2.0 / (input_size + hidden_size))
        # 合并权重矩阵 W:[D+H → 4H], b:[4H]
        self.params = {
            'W': np.random.randn(input_size + hidden_size, 4 * hidden_size).astype(np.float32) * scale,
            'b': np.zeros(4 * hidden_size, dtype=np.float32),
            'Wy': np.random.randn(hidden_size, hidden_size).astype(np.float32) * 0.01,
            'by': np.zeros(hidden_size, dtype=np.float32),
        }

    def forward(self, x: np.ndarray):
        """x: (B,T,D)  returns out:(B,T,H)"""
        B, T, D = x.shape
        H = self.H
        h = np.zeros((B, H), dtype=np.float32)
        c = np.zeros((B, H), dtype=np.float32)
        self._cache = []
        outputs = []
        for t in range(T):
            xt  = x[:, t, :]                              # (B,D)
            xh  = np.concatenate([xt, h], axis=1)        # (B,D+H)
            raw = xh @ self.params['W'] + self.params['b']# (B,4H)
            f   = sigmoid(raw[:, :H])
            i   = sigmoid(raw[:, H:2*H])
            g   = tanh_act(raw[:, 2*H:3*H])
            o   = sigmoid(raw[:, 3*H:])
            c   = f * c + i * g
            h   = o * tanh_act(c)
            self._cache.append((xt, xh, f, i, g, o, c, h,
                                raw, np.tanh(c)))
            outputs.append(h)
        out = np.stack(outputs, axis=1)                  # (B,T,H)
        # 线性变换输出
        self._out_pre = out
        y_out = out @ self.params['Wy'] + self.params['by']
        self._y_out = y_out
        return y_out

    def backward(self, dy: np.ndarray):
        """dy:(B,T,H)  returns dx:(B,T,D)"""
        B, T, D = dy.shape[0], dy.shape[1], self.D
        H = self.H
        # 先反传 Wy
        d_out  = dy @ self.params['Wy'].T            # (B,T,H)
        grads  = {
            'W' : np.zeros_like(self.params['W']),
            'b' : np.zeros_like(self.params['b']),
            'Wy': self._out_pre.reshape(-1, H).T @ dy.reshape(-1, H),
            'by': dy.sum(axis=(0,1)),
        }
        dh_next = np.zeros((B, H), dtype=np.float32)
        dc_next = np.zeros((B, H), dtype=np.float32)
        dx_all  = np.zeros((B, T, D), dtype=np.float32)

        for t in reversed(range(T)):
            xt, xh, f, i, g, o, c, h, raw, tc = self._cache[t]
            c_prev = self._cache[t-1][6] if t > 0 else np.zeros((B,H), dtype=np.float32)

            dh  = d_out[:, t, :] + dh_next
            do  = dh * tc
            dc  = dh * o * tanh_grad(tc) + dc_next
            df  = dc * c_prev
            di  = dc * g
            dg  = dc * i
            dc_prev = dc * f

            do_pre = do * sigmoid_grad(o)
            df_pre = df * sigmoid_grad(f)
            di_pre = di * sigmoid_grad(i)
            dg_pre = dg * tanh_grad(g)

            d_raw = np.concatenate([df_pre, di_pre, dg_pre, do_pre], axis=1)  # (B,4H)
            grads['W'] += xh.T @ d_raw
            grads['b'] += d_raw.sum(axis=0)

            dxh = d_raw @ self.params['W'].T             # (B, D+H)
            dx_all[:, t, :] = dxh[:, :D]
            dh_next = dxh[:, D:]
            dc_next = dc_prev

        return dx_all, grads


# ══════════════════════════════════════════════════════════════
#  Multi-Head Self-Attention
# ══════════════════════════════════════════════════════════════
class MultiHeadAttention:
    """
    Multi-Head Self-Attention
    输入/输出: (B, T, d_model)
    """
    def __init__(self, d_model: int, n_heads: int):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        scale = np.sqrt(2.0 / d_model)
        self.params = {
            'Wq': np.random.randn(d_model, d_model).astype(np.float32) * scale,
            'Wk': np.random.randn(d_model, d_model).astype(np.float32) * scale,
            'Wv': np.random.randn(d_model, d_model).astype(np.float32) * scale,
            'Wo': np.random.randn(d_model, d_model).astype(np.float32) * scale,
            'bq': np.zeros(d_model, dtype=np.float32),
            'bk': np.zeros(d_model, dtype=np.float32),
            'bv': np.zeros(d_model, dtype=np.float32),
            'bo': np.zeros(d_model, dtype=np.float32),
        }

    def forward(self, x: np.ndarray):
        """x: (B,T,d_model)"""
        B, T, d = x.shape
        H, dk = self.n_heads, self.d_k

        Q = x @ self.params['Wq'] + self.params['bq']   # (B,T,d)
        K = x @ self.params['Wk'] + self.params['bk']
        V = x @ self.params['Wv'] + self.params['bv']

        # split heads: (B,H,T,dk)
        def split(z): return z.reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        Q, K, V = split(Q), split(K), split(V)

        scores = Q @ K.transpose(0,1,3,2) / np.sqrt(dk)  # (B,H,T,T)
        A      = softmax(scores)                           # (B,H,T,T)
        ctx    = A @ V                                     # (B,H,T,dk)

        ctx = ctx.transpose(0,2,1,3).reshape(B, T, d)     # (B,T,d)
        out = ctx @ self.params['Wo'] + self.params['bo']  # (B,T,d)

        self._cache = (x, Q, K, V, scores, A, ctx, B, T, d, H, dk)
        return out

    def backward(self, dy: np.ndarray):
        x, Q, K, V, scores, A, ctx, B, T, d, H, dk = self._cache

        # Wo grad
        dWo = ctx.reshape(-1, d).T @ dy.reshape(-1, d)
        dbo = dy.sum(axis=(0,1))
        dctx = dy @ self.params['Wo'].T                   # (B,T,d)

        # reshape back to (B,H,T,dk)
        def split(z): return z.reshape(B, T, H, dk).transpose(0,2,1,3)
        dctx_h = split(dctx)

        # grad through attention
        dV = A.transpose(0,1,3,2) @ dctx_h               # (B,H,T,dk)
        dA = dctx_h @ V.transpose(0,1,3,2)               # (B,H,T,T)

        # softmax backward
        dscores = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
        dscores /= np.sqrt(dk)

        dQ = dscores @ K                                  # (B,H,T,dk)
        dK = dscores.transpose(0,1,3,2) @ Q

        # merge heads: (B,T,d)
        def merge(z): return z.transpose(0,2,1,3).reshape(B, T, d)
        dQ, dK, dV = merge(dQ), merge(dK), merge(dV)

        dx  = dQ @ self.params['Wq'].T
        dx += dK @ self.params['Wk'].T
        dx += dV @ self.params['Wv'].T

        x_r = x.reshape(-1, d)
        grads = {
            'Wq': x_r.T @ dQ.reshape(-1, d),
            'Wk': x_r.T @ dK.reshape(-1, d),
            'Wv': x_r.T @ dV.reshape(-1, d),
            'Wo': dWo,
            'bq': dQ.sum(axis=(0,1)),
            'bk': dK.sum(axis=(0,1)),
            'bv': dV.sum(axis=(0,1)),
            'bo': dbo,
        }
        return dx, grads


# ══════════════════════════════════════════════════════════════
#  Transformer Encoder Block
# ══════════════════════════════════════════════════════════════
class TransformerBlock:
    """
    Transformer Encoder: Attention + Add&Norm + FFN + Add&Norm
    输入/输出: (B, T, d_model)
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        self.attn = MultiHeadAttention(d_model, n_heads)
        scale = np.sqrt(2.0 / d_model)
        self.params = {
            'W1' : np.random.randn(d_model, d_ff).astype(np.float32) * scale,
            'b1' : np.zeros(d_ff,    dtype=np.float32),
            'W2' : np.random.randn(d_ff, d_model).astype(np.float32) * scale,
            'b2' : np.zeros(d_model, dtype=np.float32),
            'g1' : np.ones(d_model,  dtype=np.float32),  # LN1 gain
            'b_1': np.zeros(d_model, dtype=np.float32),  # LN1 bias
            'g2' : np.ones(d_model,  dtype=np.float32),  # LN2 gain
            'b_2': np.zeros(d_model, dtype=np.float32),  # LN2 bias
        }

    def get_all_params(self):
        """返回所有参数字典（包含attn参数）"""
        p = dict(self.params)
        for k, v in self.attn.params.items():
            p['attn_' + k] = v
        return p

    def forward(self, x: np.ndarray):
        # ── 自注意力 + 残差 + LN ──
        a_out  = self.attn.forward(x)
        r1     = x + a_out                                           # 残差
        ln1, xn1, mu1, var1 = layer_norm(r1, self.params['g1'],
                                          self.params['b_1'])
        # ── FFN + 残差 + LN ──
        ff1    = relu(ln1 @ self.params['W1'] + self.params['b1'])  # (B,T,d_ff)
        ff2    = ff1 @ self.params['W2'] + self.params['b2']        # (B,T,d_model)
        r2     = ln1 + ff2
        ln2, xn2, mu2, var2 = layer_norm(r2, self.params['g2'],
                                          self.params['b_2'])
        self._cache = (x, a_out, r1, xn1, mu1, var1,
                       ln1, ff1, ff2, r2, xn2, mu2, var2)
        return ln2

    def backward(self, dy: np.ndarray):
        x, a_out, r1, xn1, mu1, var1, ln1, ff1, ff2, r2, xn2, mu2, var2 = self._cache
        grads = {}

        # ── LN2 backward ──
        dr2, dg2, db_2 = layer_norm_grad(dy, r2, xn2, var2, self.params['g2'])
        grads['g2']  = dg2
        grads['b_2'] = db_2

        # ── FFN backward ──
        dln1_from_r2 = dr2                                  # residual: dln1 +=
        dff2  = dr2
        dff1  = dff2 @ self.params['W2'].T
        grads['W2'] = ff1.reshape(-1, ff1.shape[-1]).T @ dff2.reshape(-1, dff2.shape[-1])
        grads['b2'] = dff2.sum(axis=(0,1))
        dff1_pre = dff1 * relu_grad(ln1 @ self.params['W1'] + self.params['b1'])
        grads['W1'] = ln1.reshape(-1, ln1.shape[-1]).T @ dff1_pre.reshape(-1, dff1_pre.shape[-1])
        grads['b1'] = dff1_pre.sum(axis=(0,1))
        dln1 = dff1_pre @ self.params['W1'].T + dln1_from_r2

        # ── LN1 backward ──
        dr1, dg1, db_1 = layer_norm_grad(dln1, r1, xn1, var1, self.params['g1'])
        grads['g1']  = dg1
        grads['b_1'] = db_1

        # ── Attention backward ──
        da_out = dr1
        dx_from_attn, attn_grads = self.attn.backward(da_out)
        dx = dr1 + dx_from_attn                             # residual

        for k, v in attn_grads.items():
            grads['attn_' + k] = v

        return dx, grads


# ══════════════════════════════════════════════════════════════
#  完整的 LSTM + Transformer 模型
# ══════════════════════════════════════════════════════════════
class LSTMTransformerModel:
    """
    雷达模式识别模型
    Architecture:
        Input (B,T,D_in)
          → Linear Projection (D_in → d_model)
          → LSTM (d_model → d_model)
          → Transformer Encoder (d_model, n_heads, d_ff)
          → Global Avg Pool (B, d_model)
          → FC1 (d_model → d_hidden) + ReLU
          → FC2 (d_hidden → N_classes) + Sigmoid
    """

    def __init__(self, input_size: int, d_model: int = 64, n_heads: int = 4,
                 d_ff: int = 128, d_hidden: int = 64, n_classes: int = 6):
        self.d_model = d_model
        self.n_classes = n_classes

        # 输入投影
        scale = np.sqrt(2.0 / input_size)
        self.proj_params = {
            'W': np.random.randn(input_size, d_model).astype(np.float32) * scale,
            'b': np.zeros(d_model, dtype=np.float32),
        }

        # LSTM
        self.lstm = LSTMLayer(d_model, d_model)

        # Transformer
        self.transformer = TransformerBlock(d_model, n_heads, d_ff)

        # 分类头
        scale2 = np.sqrt(2.0 / d_model)
        self.head_params = {
            'W1': np.random.randn(d_model,   d_hidden).astype(np.float32) * scale2,
            'b1': np.zeros(d_hidden, dtype=np.float32),
            'W2': np.random.randn(d_hidden,  n_classes).astype(np.float32) * 0.01,
            'b2': np.zeros(n_classes, dtype=np.float32),
        }

    # ─────────────────────────────────────────
    def forward(self, x: np.ndarray, training: bool = True):
        """x: (B,T,D_in) → logits:(B,n_classes)"""
        # 输入投影
        B, T, D = x.shape
        xp = x.reshape(-1, D) @ self.proj_params['W'] + self.proj_params['b']
        xp = xp.reshape(B, T, self.d_model)                 # (B,T,d_model)

        # LSTM
        lstm_out = self.lstm.forward(xp)                     # (B,T,d_model)

        # Transformer
        tr_out = self.transformer.forward(lstm_out)          # (B,T,d_model)

        # Global average pooling
        pooled = tr_out.mean(axis=1)                         # (B,d_model)

        # Classification head
        h1    = relu(pooled @ self.head_params['W1'] + self.head_params['b1'])
        logits = h1 @ self.head_params['W2'] + self.head_params['b2']   # (B,n_classes)
        probs  = sigmoid(logits)

        self._cache_fwd = (x, xp, lstm_out, tr_out, pooled, h1, logits, probs, B, T, D)
        return probs

    # ─────────────────────────────────────────
    def backward(self, y_true: np.ndarray):
        """二元交叉熵损失反传"""
        x, xp, lstm_out, tr_out, pooled, h1, logits, probs, B, T, D = self._cache_fwd

        # ── 损失 & 输出层梯度 ──
        # BCE: dL/dlogits = (p - y) / B
        d_logits = (probs - y_true) / B                     # (B,n_classes)

        # ── 分类头反传 ──
        head_grads = {}
        head_grads['W2']  = h1.T @ d_logits
        head_grads['b2']  = d_logits.sum(axis=0)
        dh1 = d_logits @ self.head_params['W2'].T
        dh1_pre = dh1 * relu_grad(pooled @ self.head_params['W1'] + self.head_params['b1'])
        head_grads['W1']  = pooled.T @ dh1_pre
        head_grads['b1']  = dh1_pre.sum(axis=0)
        d_pooled = dh1_pre @ self.head_params['W1'].T       # (B,d_model)

        # ── 全局平均池化反传 ──
        d_tr_out = np.broadcast_to(d_pooled[:, np.newaxis, :] / T,
                                   tr_out.shape).copy()     # (B,T,d_model)

        # ── Transformer反传 ──
        d_lstm_out, tr_grads = self.transformer.backward(d_tr_out)  # (B,T,d_model)

        # ── LSTM反传 ──
        d_xp, lstm_grads = self.lstm.backward(d_lstm_out)  # (B,T,d_model)

        # ── 投影层反传 ──
        d_xp_r = d_xp.reshape(-1, self.d_model)
        x_r    = x.reshape(-1, D)
        proj_grads = {
            'W': x_r.T @ d_xp_r,
            'b': d_xp_r.sum(axis=0),
        }

        return {
            'proj':   proj_grads,
            'lstm':   lstm_grads,
            'tr':     tr_grads,
            'head':   head_grads,
        }

    # ─────────────────────────────────────────
    def loss(self, probs: np.ndarray, y_true: np.ndarray) -> float:
        """二元交叉熵损失"""
        eps = 1e-7
        bce = -(y_true * np.log(probs + eps) +
                (1 - y_true) * np.log(1 - probs + eps))
        return float(bce.mean())

    # ─────────────────────────────────────────
    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.forward(x, training=False)
        return (probs >= threshold).astype(np.int32)

    # ─────────────────────────────────────────
    def get_all_params(self):
        """返回所有参数组"""
        return {
            'proj': self.proj_params,
            'lstm': self.lstm.params,
            'tr':   self.transformer.get_all_params(),
            'head': self.head_params,
        }


# ══════════════════════════════════════════════════════════════
#  快速自测
# ══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    B, T, D = 4, 20, 33
    x = np.random.randn(B, T, D).astype(np.float32)
    y = (np.random.rand(B, 6) > 0.5).astype(np.float32)

    model = LSTMTransformerModel(input_size=D, d_model=32, n_heads=4,
                                  d_ff=64, d_hidden=32, n_classes=6)
    probs = model.forward(x)
    print(f"前向传播输出形状: {probs.shape}")
    print(f"概率范围: [{probs.min():.4f}, {probs.max():.4f}]")

    loss_val = model.loss(probs, y)
    print(f"损失值: {loss_val:.4f}")

    grads = model.backward(y)
    print(f"反向传播完成, 梯度组数: {len(grads)}")
    print("模型自测通过 ✓")