"""
雷达信号数据集生成模块
支持6种雷达模式: CW, LFM, BPSK, NLFM, Barker13, StepFreq
支持混叠信号（多标签）生成
"""
import numpy as np
from scipy import signal as sp_signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 使用中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
np.random.seed(42)

# ─────────────────────────────────────────────
# 雷达信号模式配置
# ─────────────────────────────────────────────
MODE_NAMES  = ['CW', 'LFM', 'BPSK', 'NLFM', 'Barker13', 'StepFreq']
MODE_COLORS = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336', '#00BCD4']
N_MODES     = len(MODE_NAMES)

# ─────────────────────────────────────────────
# 信号生成器
# ─────────────────────────────────────────────
class RadarSignalGenerator:
    """生成6种雷达体制信号（复IQ形式）"""

    def __init__(self, fs: float = 1e6, N: int = 512):
        self.fs = fs          # 采样率
        self.N  = N           # 每段采样点数
        self.dt = 1.0 / fs
        self.T  = N / fs      # 持续时长
        self.t  = np.arange(N) * self.dt

    # ── 6种信号体制 ──────────────────────────

    def _cw(self, snr_db):
        f0 = np.random.uniform(80e3, 150e3)
        s = np.exp(2j * np.pi * f0 * self.t)
        return self._awgn(s, snr_db)

    def _lfm(self, snr_db):
        f0 = np.random.uniform(30e3,  80e3)
        bw = np.random.uniform(100e3, 300e3)
        k  = bw / self.T
        ph = 2 * np.pi * (f0 * self.t + 0.5 * k * self.t**2)
        s  = np.exp(1j * ph)
        return self._awgn(s, snr_db)

    def _bpsk(self, snr_db):
        f0        = np.random.uniform(80e3, 150e3)
        chip_rate = np.random.uniform(30e3,  60e3)
        n_chips   = max(2, int(self.T * chip_rate))
        chips     = np.random.choice([-1, 1], size=n_chips)
        cs        = max(1, int(self.fs / chip_rate))
        code      = np.repeat(chips, cs)[:self.N]
        code      = np.pad(code, (0, self.N - len(code)))
        s         = code * np.exp(2j * np.pi * f0 * self.t)
        return self._awgn(s, snr_db)

    def _nlfm(self, snr_db):
        """非线性FM：正弦调频"""
        f0 = np.random.uniform(30e3,  80e3)
        bw = np.random.uniform(100e3, 300e3)
        ph = 2*np.pi*f0*self.t + (bw*self.T/(2*np.pi)) * np.sin(2*np.pi*self.t/self.T)
        s  = np.exp(1j * ph)
        return self._awgn(s, snr_db)

    def _barker13(self, snr_db):
        f0      = np.random.uniform(80e3, 150e3)
        cr      = np.random.uniform(20e3,  50e3)
        barker  = np.array([1,1,1,1,1,-1,-1,1,1,-1,1,-1,1], dtype=float)
        cs      = max(1, int(self.fs / cr))
        tile_n  = int(np.ceil(self.N / (13 * cs)))
        code    = np.tile(np.repeat(barker, cs), tile_n)[:self.N]
        s       = code * np.exp(2j * np.pi * f0 * self.t)
        return self._awgn(s, snr_db)

    def _stepfreq(self, snr_db):
        n_steps  = np.random.randint(4, 7)
        f_start  = np.random.uniform(40e3, 80e3)
        step_bw  = np.random.uniform(20e3, 50e3)
        seg_len  = self.N // n_steps
        s        = np.zeros(self.N, dtype=complex)
        for i in range(n_steps):
            f   = f_start + i * step_bw
            sl  = slice(i * seg_len, min((i+1) * seg_len, self.N))
            s[sl] = np.exp(2j * np.pi * f * self.t[sl])
        return self._awgn(s, snr_db)

    # ── 工具方法 ─────────────────────────────

    def _awgn(self, s: np.ndarray, snr_db: float) -> np.ndarray:
        """加复高斯白噪声"""
        sp  = np.mean(np.abs(s)**2)
        np_ = sp / (10 ** (snr_db / 10))
        n   = np.sqrt(np_/2) * (np.random.randn(len(s)) + 1j*np.random.randn(len(s)))
        return s + n

    def generate(self, mode_idx: int, snr_db: float = None) -> np.ndarray:
        """生成单一体制信号"""
        if snr_db is None:
            snr_db = np.random.uniform(10, 25)
        fns = [self._cw, self._lfm, self._bpsk, self._nlfm, self._barker13, self._stepfreq]
        return fns[mode_idx](snr_db)

    def generate_mixed(self, mode_indices, snr_range=(8, 20)):
        """生成混叠信号（多种体制叠加）"""
        mixed = np.zeros(self.N, dtype=complex)
        for idx in mode_indices:
            snr_db = np.random.uniform(*snr_range)
            mixed += self.generate(idx, snr_db)
        amp = np.max(np.abs(mixed)) + 1e-8
        mixed /= amp
        label = np.zeros(N_MODES, dtype=np.float32)
        label[list(mode_indices)] = 1.0
        return mixed, label


# ─────────────────────────────────────────────
# 特征提取器
# ─────────────────────────────────────────────
class FeatureExtractor:
    """
    从IQ信号提取时频特征序列
    输出形状: (seq_len, n_features)
    """

    def __init__(self, N=512, nperseg=64, noverlap=48):
        self.N       = N
        self.nperseg = nperseg
        self.noverlap= noverlap
        # 预计算输出维度
        dummy = np.zeros(N, dtype=complex)
        _, _, Z = sp_signal.stft(dummy, nperseg=nperseg, noverlap=noverlap)
        self.n_freq  = Z.shape[0]   # 频率维度
        self.seq_len = Z.shape[1]   # 时间步数
        self.n_feat  = self.n_freq  # 特征维度

    def extract(self, iq: np.ndarray) -> np.ndarray:
        """提取STFT幅度谱序列"""
        _, _, Zxx = sp_signal.stft(iq, nperseg=self.nperseg, noverlap=self.noverlap)
        mag = np.abs(Zxx)                    # (n_freq, seq_len)
        mag = mag / (mag.max() + 1e-8)      # 归一化
        feat = mag.T.astype(np.float32)     # (seq_len, n_freq)
        return feat


# ─────────────────────────────────────────────
# 数据集构建
# ─────────────────────────────────────────────
def build_dataset(n_samples=3000, val_ratio=0.2, test_ratio=0.1,
                  n_signal=512, snr_range=(8, 22)):
    """
    构建训练/验证/测试数据集
    混叠策略：随机选1~3种体制叠加
    """
    gen  = RadarSignalGenerator(N=n_signal)
    feat = FeatureExtractor(N=n_signal)

    X_list, Y_list = [], []

    # 保证每种组合都有足够样本
    # 单体制：6类，每类至少 n_samples//12 样本
    # 双体制混叠：15种组合
    # 三体制混叠：20种组合

    combos = []
    # 单体制
    for i in range(N_MODES):
        combos.append([i])
    # 双体制
    for i in range(N_MODES):
        for j in range(i+1, N_MODES):
            combos.append([i, j])
    # 三体制（部分）
    triples = [[0,1,2],[0,1,3],[0,2,4],[1,2,5],[2,3,4],[3,4,5]]
    combos += triples

    n_per_combo = max(20, n_samples // len(combos))
    
    for combo in combos:
        for _ in range(n_per_combo):
            snr = np.random.uniform(*snr_range)
            iq, label = gen.generate_mixed(combo, snr_range=(snr-2, snr+2))
            x = feat.extract(iq)
            X_list.append(x)
            Y_list.append(label)

    X = np.array(X_list, dtype=np.float32)   # (N, seq_len, n_feat)
    Y = np.array(Y_list, dtype=np.float32)   # (N, N_MODES)

    # 打乱
    idx = np.random.permutation(len(X))
    X, Y = X[idx], Y[idx]

    n_total = len(X)
    n_test  = int(n_total * test_ratio)
    n_val   = int(n_total * val_ratio)
    n_train = n_total - n_val - n_test

    splits = {
        'train': (X[:n_train],             Y[:n_train]),
        'val':   (X[n_train:n_train+n_val], Y[n_train:n_train+n_val]),
        'test':  (X[n_train+n_val:],        Y[n_train+n_val:]),
    }

    seq_len = X.shape[1]
    n_feat  = X.shape[2]

    print(f"数据集统计:")
    print(f"  总样本数   : {n_total}")
    print(f"  训练集     : {n_train}")
    print(f"  验证集     : {n_val}")
    print(f"  测试集     : {n_test}")
    print(f"  序列长度   : {seq_len}")
    print(f"  特征维度   : {n_feat}")
    print(f"  标签分布   :")
    for i, name in enumerate(MODE_NAMES):
        cnt = int(Y[:, i].sum())
        print(f"    {name:10s}: {cnt} ({100*cnt/n_total:.1f}%)")

    return splits, seq_len, n_feat


# ─────────────────────────────────────────────
# 可视化工具
# ─────────────────────────────────────────────
def plot_signal_examples(save_path=None):
    """可视化6种基础信号的时域和时频图"""
    gen  = RadarSignalGenerator(N=512)
    feat = FeatureExtractor(N=512)

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('雷达信号体制样例（IQ幅度 & 时频图）', fontsize=16, fontweight='bold', y=0.98)

    gs = gridspec.GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.35)

    for i, (name, color) in enumerate(zip(MODE_NAMES, MODE_COLORS)):
        iq = gen.generate(i, snr_db=20)
        f  = feat.extract(iq)

        # 时域幅度
        ax1 = fig.add_subplot(gs[0, i])
        ax1.plot(np.abs(iq)[:128], color=color, linewidth=0.8)
        ax1.set_title(name, fontsize=12, color=color, fontweight='bold')
        ax1.set_xlabel('样本', fontsize=8)
        ax1.set_ylabel('幅度', fontsize=8)
        ax1.tick_params(labelsize=7)
        ax1.grid(True, alpha=0.3)

        # 时频图
        ax2 = fig.add_subplot(gs[1, i])
        ax2.imshow(f.T, aspect='auto', origin='lower',
                   cmap='viridis', interpolation='nearest')
        ax2.set_title(f'{name} 时频图', fontsize=10)
        ax2.set_xlabel('时间步', fontsize=8)
        ax2.set_ylabel('频率bins', fontsize=8)
        ax2.tick_params(labelsize=7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"已保存: {save_path}")
    plt.close()


def plot_mixed_examples(save_path=None):
    """可视化混叠信号样例"""
    gen  = RadarSignalGenerator(N=512)
    feat = FeatureExtractor(N=512)

    examples = [
        ([0, 1],    'CW + LFM'),
        ([1, 2],    'LFM + BPSK'),
        ([0, 3, 4], 'CW + NLFM + Barker13'),
        ([2, 5],    'BPSK + StepFreq'),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle('混叠雷达信号样例', fontsize=15, fontweight='bold')

    for col, (modes, title) in enumerate(examples):
        iq, label = gen.generate_mixed(modes)
        f = feat.extract(iq)

        # 时域
        ax = axes[0, col]
        ax.plot(np.abs(iq)[:256], color='#1976D2', linewidth=0.8)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('样本点', fontsize=9)
        ax.set_ylabel('幅度', fontsize=9)
        ax.grid(True, alpha=0.3)
        # 标注混叠体制
        lbl_txt = ' + '.join([MODE_NAMES[m] for m in modes])
        ax.text(0.02, 0.95, lbl_txt, transform=ax.transAxes,
                fontsize=8, va='top', color='red',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 时频
        ax2 = axes[1, col]
        im = ax2.imshow(f.T, aspect='auto', origin='lower',
                        cmap='plasma', interpolation='nearest')
        ax2.set_title(f'{title} 时频图', fontsize=10)
        ax2.set_xlabel('时间步', fontsize=9)
        ax2.set_ylabel('频率bins', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"已保存: {save_path}")
    plt.close()


if __name__ == '__main__':
    plot_signal_examples(r'C:\Users\22869\Desktop\zhongqi\output\01_signal_examples.png')
    plot_mixed_examples(r'C:\Users\22869\Desktop\zhongqi\output\02_mixed_examples.png')
    splits, seq_len, n_feat = build_dataset(n_samples=3000)
    print("\n数据集构建完成")