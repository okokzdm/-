"""
雷达模式识别 — 训练 & 评估主程序
LSTM + Transformer (纯NumPy实现)
"""
import os
print("当前工作目录：", os.getcwd())
print("train.py 文件所在目录：", os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import matplotlib.cm as cm
from sklearn.metrics import (classification_report, multilabel_confusion_matrix,
                              f1_score, hamming_loss, precision_recall_fscore_support)
import os, time
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from radar_dataset2 import (build_dataset, plot_signal_examples, plot_mixed_examples,
                            MODE_NAMES, MODE_COLORS, N_MODES, RadarSignalGenerator,
                            FeatureExtractor)
from radar_model import LSTMTransformerModel, Adam

np.random.seed(42)
OUT = '/mnt/user-data/outputs'
os.makedirs(OUT, exist_ok=True)


# ══════════════════════════════════════════════════════════════
#  训练器
# ══════════════════════════════════════════════════════════════
class Trainer:
    def __init__(self, model: LSTMTransformerModel,
                 lr=8e-4, batch_size=32):
        self.model = model
        self.bs    = batch_size
        # 分组学习率
        self.opt_proj = Adam(lr=lr)
        self.opt_lstm = Adam(lr=lr)
        self.opt_tr   = Adam(lr=lr * 0.5)
        self.opt_head = Adam(lr=lr)

        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_f1':   [], 'val_f1':   [],
        }

    def _step(self, xb, yb):
        probs = self.model.forward(xb, training=True)
        loss  = self.model.loss(probs, yb)
        grads = self.model.backward(yb)

        all_p = self.model.get_all_params()
        self.opt_proj.step(all_p['proj'], grads['proj'])
        self.opt_lstm.step(all_p['lstm'], grads['lstm'])
        self.opt_tr.step(  all_p['tr'],   grads['tr'])
        self.opt_head.step(all_p['head'], grads['head'])

        return loss, probs

    def _eval(self, X, Y):
        n = len(X)
        losses, preds = [], []
        for s in range(0, n, self.bs * 2):
            e  = min(s + self.bs * 2, n)
            xb = X[s:e]; yb = Y[s:e]
            probs = self.model.forward(xb, training=False)
            losses.append(self.model.loss(probs, yb))
            preds.append((probs >= 0.5).astype(int))
        pred_all = np.vstack(preds)
        f1 = f1_score(Y[:len(pred_all)], pred_all, average='macro', zero_division=0)
        return float(np.mean(losses)), f1

    def train(self, splits, epochs=60):
        Xtr, Ytr = splits['train']
        Xv,  Yv  = splits['val']
        n_tr = len(Xtr)

        print(f"\n{'─'*60}")
        print(f"  开始训练  批大小={self.bs}  epochs={epochs}")
        print(f"  训练集={n_tr}  验证集={len(Xv)}")
        print(f"{'─'*60}")

        best_val_f1   = 0.0
        best_params   = None
        patience      = 12
        no_improve    = 0

        for ep in range(1, epochs + 1):
            t0   = time.time()
            idx  = np.random.permutation(n_tr)
            Xtr, Ytr = Xtr[idx], Ytr[idx]

            ep_losses = []
            ep_preds  = []
            ep_true   = []

            for s in range(0, n_tr, self.bs):
                e  = min(s + self.bs, n_tr)
                xb = Xtr[s:e]; yb = Ytr[s:e]
                loss, probs = self._step(xb, yb)
                ep_losses.append(loss)
                ep_preds.append((probs >= 0.5).astype(int))
                ep_true.append(yb)

            tr_loss = float(np.mean(ep_losses))
            tr_pred = np.vstack(ep_preds)
            tr_true = np.vstack(ep_true)
            tr_f1   = f1_score(tr_true, tr_pred, average='macro', zero_division=0)

            val_loss, val_f1 = self._eval(Xv, Yv)

            self.history['train_loss'].append(tr_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_f1'].append(tr_f1)
            self.history['val_f1'].append(val_f1)

            dt = time.time() - t0
            if ep % 5 == 0 or ep == 1:
                print(f"  Epoch {ep:3d}/{epochs} | "
                      f"tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} | "
                      f"tr_F1={tr_f1:.4f} val_F1={val_f1:.4f} | {dt:.1f}s")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                no_improve  = 0
                import copy
                best_params = copy.deepcopy(self.model.get_all_params())
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  早停: {patience} epochs无提升，停止训练")
                    break

        print(f"\n  最佳验证集 F1 = {best_val_f1:.4f}")
        # 恢复最佳参数
        if best_params is not None:
            _restore_params(self.model, best_params)
        return self.history


def _restore_params(model, saved):
    """从保存的参数字典中恢复"""
    import copy
    for k in model.proj_params:
        model.proj_params[k] = copy.deepcopy(saved['proj'][k])
    for k in model.lstm.params:
        model.lstm.params[k] = copy.deepcopy(saved['lstm'][k])
    for k in model.head_params:
        model.head_params[k] = copy.deepcopy(saved['head'][k])
    all_tr = model.transformer.get_all_params()
    for k in all_tr:
        if k.startswith('attn_'):
            ak = k[5:]
            model.transformer.attn.params[ak] = copy.deepcopy(saved['tr'][k])
        else:
            model.transformer.params[k] = copy.deepcopy(saved['tr'][k])


# ══════════════════════════════════════════════════════════════
#  评估 & 可视化
# ══════════════════════════════════════════════════════════════
def evaluate_and_visualize(model, splits, history):
    Xte, Yte = splits['test']

    # ── 批量预测 ──
    BS = 64
    probs_all, preds_all = [], []
    for s in range(0, len(Xte), BS):
        xb = Xte[s:s+BS]
        pr = model.forward(xb, training=False)
        probs_all.append(pr)
        preds_all.append((pr >= 0.5).astype(int))

    probs = np.vstack(probs_all)
    preds = np.vstack(preds_all)
    y_true = Yte[:len(preds)]

    # ── 指标计算 ──
    hl    = hamming_loss(y_true, preds)
    macro_f1 = f1_score(y_true, preds, average='macro',  zero_division=0)
    micro_f1 = f1_score(y_true, preds, average='micro',  zero_division=0)
    prec, rec, f1s, _ = precision_recall_fscore_support(y_true, preds, zero_division=0)

    print(f"\n{'═'*60}")
    print(f"  测试集评估结果")
    print(f"{'═'*60}")
    print(f"  Hamming Loss   : {hl:.4f}")
    print(f"  Macro F1       : {macro_f1:.4f}")
    print(f"  Micro F1       : {micro_f1:.4f}")
    print(f"  各体制 F1      :")
    for i, n in enumerate(MODE_NAMES):
        print(f"    {n:12s}: P={prec[i]:.3f}  R={rec[i]:.3f}  F1={f1s[i]:.3f}")
    print(classification_report(y_true, preds,
                                  target_names=MODE_NAMES, zero_division=0))

    # ══════════════════════════
    # 图1: 训练曲线
    # ══════════════════════════
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('LSTM+Transformer 训练过程', fontsize=15, fontweight='bold')

    ep = range(1, len(history['train_loss'])+1)
    ax = axes[0]
    ax.plot(ep, history['train_loss'], label='训练损失', color='#2196F3', lw=2)
    ax.plot(ep, history['val_loss'],   label='验证损失', color='#F44336', lw=2, ls='--')
    ax.set_xlabel('Epoch'); ax.set_ylabel('BCE Loss')
    ax.set_title('损失曲线'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(ep, history['train_f1'], label='训练F1', color='#4CAF50', lw=2)
    ax.plot(ep, history['val_f1'],   label='验证F1', color='#FF9800', lw=2, ls='--')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Macro F1')
    ax.set_title('F1分数曲线'); ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(f'{OUT}/03_training_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: 03_training_curve.png")

    # ══════════════════════════
    # 图2: 多标签混淆矩阵（每个体制一张）
    # ══════════════════════════
    mcm = multilabel_confusion_matrix(y_true, preds)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle('各体制二分类混淆矩阵', fontsize=15, fontweight='bold')

    for i, (ax, name, color) in enumerate(zip(axes.flat, MODE_NAMES, MODE_COLORS)):
        cm_i = mcm[i]
        im   = ax.imshow(cm_i, cmap='Blues', vmin=0)
        ax.set_title(name, fontsize=13, color=color, fontweight='bold')
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(['预测:否','预测:是'])
        ax.set_yticklabels(['真实:否','真实:是'])
        for r in range(2):
            for c_ in range(2):
                ax.text(c_, r, str(cm_i[r, c_]),
                        ha='center', va='center', fontsize=14,
                        color='white' if cm_i[r,c_] > cm_i.max()*0.6 else 'black')
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(f'{OUT}/04_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: 04_confusion_matrix.png")

    # ══════════════════════════
    # 图3: 各体制 Precision / Recall / F1
    # ══════════════════════════
    x_pos = np.arange(N_MODES)
    fig, ax = plt.subplots(figsize=(12, 6))
    w = 0.25
    bars_p = ax.bar(x_pos - w, prec, w, label='Precision', color='#2196F3', alpha=0.85)
    bars_r = ax.bar(x_pos,     rec,  w, label='Recall',    color='#4CAF50', alpha=0.85)
    bars_f = ax.bar(x_pos + w, f1s,  w, label='F1',        color='#FF5722', alpha=0.85)
    ax.set_xticks(x_pos); ax.set_xticklabels(MODE_NAMES, fontsize=11)
    ax.set_ylim(0, 1.1); ax.set_ylabel('Score', fontsize=12)
    ax.set_title('各体制识别性能 (Precision / Recall / F1)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.axhline(0.9, ls='--', color='gray', alpha=0.5, label='0.9基准线')
    ax.grid(True, axis='y', alpha=0.3)
    for bars in [bars_p, bars_r, bars_f]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+0.01,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=8)
    plt.tight_layout()
    plt.savefig(f'{OUT}/05_per_class_metrics.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: 05_per_class_metrics.png")

    # ══════════════════════════
    # 图4: 混叠信号识别演示（案例展示）
    # ══════════════════════════
    demo_combos = [
        ([0],       'CW 单体制'),
        ([1, 2],    'LFM + BPSK 混叠'),
        ([0, 3, 4], 'CW + NLFM + Barker13 三体制'),
        ([2, 5],    'BPSK + StepFreq 混叠'),
        ([1, 3],    'LFM + NLFM 混叠'),
        ([0,1,2,3], '四种信号混叠'),
    ]
    gen_demo  = RadarSignalGenerator(N=512)
    feat_demo = FeatureExtractor(N=512)

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle('混叠雷达信号识别演示（LSTM+Transformer）',
                  fontsize=16, fontweight='bold', y=0.99)
    outer = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

    for idx, (modes, title) in enumerate(demo_combos):
        row, col = divmod(idx, 2)
        inner = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[row, col],
                                                  hspace=0.4, wspace=0.3)

        iq, true_label = gen_demo.generate_mixed(modes, snr_range=(10, 15))
        xfeat = feat_demo.extract(iq)
        xin   = xfeat[np.newaxis]   # (1, T, D)
        prob  = model.forward(xin, training=False)[0]
        pred  = (prob >= 0.5).astype(int)

        # 时域
        ax0 = fig.add_subplot(inner[0, 0])
        ax0.plot(np.abs(iq)[:256], color='#1565C0', lw=0.9)
        ax0.set_title('IQ幅度', fontsize=9); ax0.set_xlabel('样本', fontsize=8)
        ax0.grid(True, alpha=0.3); ax0.tick_params(labelsize=7)

        # 时频
        ax1 = fig.add_subplot(inner[0, 1])
        ax1.imshow(xfeat.T, aspect='auto', origin='lower',
                   cmap='plasma', interpolation='nearest')
        ax1.set_title('时频图(STFT)', fontsize=9); ax1.tick_params(labelsize=7)

        # 概率条形图
        ax2 = fig.add_subplot(inner[1, :])
        colors_bar = [MODE_COLORS[i] if pred[i] else '#BDBDBD' for i in range(N_MODES)]
        bars = ax2.bar(MODE_NAMES, prob, color=colors_bar, alpha=0.85, edgecolor='white')
        ax2.axhline(0.5, ls='--', color='red', lw=1.2, alpha=0.7, label='阈值=0.5')
        ax2.set_ylim(0, 1.05); ax2.set_ylabel('置信度', fontsize=8)
        ax2.tick_params(labelsize=8); ax2.legend(fontsize=7)
        ax2.grid(True, axis='y', alpha=0.3)

        # 标注真实标签 vs 预测
        true_names = [MODE_NAMES[m] for m in modes]
        pred_names = [MODE_NAMES[i] for i in range(N_MODES) if pred[i]]
        correct    = set(true_names) == set(pred_names)
        icon       = '✓' if correct else '✗'
        color_t    = 'green' if correct else 'red'

        fig.add_subplot(outer[row, col]).set_visible(False)
        ax_title = fig.add_subplot(inner[0:2, 0:2])
        ax_title.set_visible(False)

        # 在outer子图上添加标题
        inner_ax = fig.add_subplot(outer[row, col])
        inner_ax.set_visible(False)
        inner_ax.set_title(f'{icon} {title}\n'
                            f'真实: {", ".join(true_names)}\n'
                            f'预测: {", ".join(pred_names) if pred_names else "无"}',
                            fontsize=10, color=color_t, fontweight='bold',
                            loc='left', pad=2)

    plt.savefig(f'{OUT}/06_demo_recognition.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: 06_demo_recognition.png")

    # ══════════════════════════
    # 图5: 噪声鲁棒性分析
    # ══════════════════════════
    snr_list  = list(range(0, 30, 3))
    snr_f1s   = []
    gen_r     = RadarSignalGenerator(N=512)
    feat_r    = FeatureExtractor(N=512)
    test_combos = [[0],[1],[2],[3],[4],[5],[0,1],[1,2],[2,3]]

    for snr_db in snr_list:
        ys, ps = [], []
        for _ in range(30):
            c = test_combos[np.random.randint(len(test_combos))]
            iq, lbl = gen_r.generate_mixed(c, snr_range=(snr_db, snr_db+0.1))
            xin = feat_r.extract(iq)[np.newaxis]
            pr  = model.forward(xin, training=False)[0]
            ys.append(lbl); ps.append((pr >= 0.5).astype(int))
        snr_f1s.append(f1_score(np.array(ys), np.array(ps),
                                 average='macro', zero_division=0))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(snr_list, snr_f1s, 'o-', color='#2196F3', lw=2.5,
            markersize=7, markerfacecolor='white', markeredgewidth=2)
    ax.fill_between(snr_list, snr_f1s, alpha=0.15, color='#2196F3')
    ax.axhline(0.8, ls='--', color='#FF5722', alpha=0.7, label='F1=0.8 参考线')
    ax.set_xlabel('SNR (dB)', fontsize=13)
    ax.set_ylabel('Macro F1',  fontsize=13)
    ax.set_title('不同SNR下的识别性能（鲁棒性分析）', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    ax.set_xlim(min(snr_list)-1, max(snr_list)+1)
    ax.set_ylim(0, 1.05)
    for s, f in zip(snr_list, snr_f1s):
        ax.annotate(f'{f:.2f}', (s, f), textcoords='offset points',
                    xytext=(0, 8), ha='center', fontsize=8)
    plt.tight_layout()
    plt.savefig(f'{OUT}/07_snr_robustness.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("已保存: 07_snr_robustness.png")

    # ══════════════════════════
    # 图6: 模型架构图
    # ══════════════════════════
    _draw_architecture(f'{OUT}/08_architecture.png')

    return macro_f1


def _draw_architecture(save_path):
    """绘制模型架构示意图"""
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_xlim(0, 16); ax.set_ylim(0, 7); ax.axis('off')
    fig.patch.set_facecolor('#FAFAFA')
    ax.set_facecolor('#FAFAFA')

    fig.suptitle('LSTM + Transformer 雷达模式识别架构', fontsize=16, fontweight='bold')

    blocks = [
        (0.4,  '混叠雷达信号\n(IQ数据)',         '#E3F2FD', '#1565C0'),
        (2.2,  'STFT特征提取\n(B,T,D)',           '#E8F5E9', '#2E7D32'),
        (4.0,  '线性投影\n(D→d_model)',            '#FFF3E0', '#E65100'),
        (5.8,  'LSTM层\n(时序建模)',               '#F3E5F5', '#6A1B9A'),
        (7.8,  'Multi-Head\nAttention\n(全局依赖)', '#FCE4EC', '#880E4F'),
        (9.8,  'Add & Norm\n+FFN\n+Add & Norm',    '#E0F7FA', '#006064'),
        (11.8, 'Global Avg\nPooling',              '#FFF9C4', '#F57F17'),
        (13.4, 'FC+ReLU\n→ Sigmoid',              '#EFEBE9', '#4E342E'),
        (15.0, '多标签输出\n(6种模式)',              '#E8EAF6', '#283593'),
    ]

    for x, label, fcolor, ecolor in blocks:
        rect = plt.Rectangle((x-0.35, 2.5), 1.5, 2.0,
                               facecolor=fcolor, edgecolor=ecolor,
                               linewidth=2, zorder=3, clip_on=False)
        ax.add_patch(rect)
        ax.text(x + 0.4, 3.5, label, ha='center', va='center',
                fontsize=8.5, fontweight='bold', color=ecolor,
                zorder=4, clip_on=False)

    # 连接箭头
    xs = [x for x, *_ in blocks]
    for i in range(len(xs)-1):
        ax.annotate('', xy=(xs[i+1]-0.35, 3.5), xytext=(xs[i]+1.15, 3.5),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.8),
                    zorder=5, clip_on=False)

    # LSTM + Transformer 括号
    def brace(x1, x2, y, label, color):
        ax.annotate('', xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle='<->', color=color, lw=2))
        ax.text((x1+x2)/2, y-0.25, label, ha='center', fontsize=9.5,
                color=color, fontweight='bold')

    brace(5.45, 7.55, 1.8, 'LSTM (时序记忆)', '#6A1B9A')
    brace(7.45, 11.45, 1.2, 'Transformer Encoder (全局注意力)', '#880E4F')

    # 图例
    legend_items = [
        Patch(facecolor='#F3E5F5', edgecolor='#6A1B9A', label='LSTM: 捕获时序依赖'),
        Patch(facecolor='#FCE4EC', edgecolor='#880E4F', label='Transformer: 全局特征融合'),
        Patch(facecolor='#E8F5E9', edgecolor='#2E7D32', label='特征提取: STFT时频特征'),
    ]
    ax.legend(handles=legend_items, loc='lower right', fontsize=10, framealpha=0.8)

    # 输入/输出标注
    ax.text(0.75, 1.8, '输入', ha='center', fontsize=10, color='#1565C0', style='italic')
    ax.text(15.35, 1.8, '输出\n(多标签)', ha='center', fontsize=10,
            color='#283593', style='italic')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: 08_architecture.png")


# ══════════════════════════════════════════════════════════════
#  主程序
# ══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=" * 60)
    print("  基于LSTM+Transformer的雷达信号体制识别系统")
    print("=" * 60)

    # 1. 可视化信号样例
    print("\n[1/5] 生成信号可视化...")
    plot_signal_examples(f'{OUT}/01_signal_examples.png')
    plot_mixed_examples(f'{OUT}/02_mixed_examples.png')

    # 2. 构建数据集
    print("\n[2/5] 构建数据集...")
    splits, seq_len, n_feat = build_dataset(n_samples=4000, n_signal=512)

    # 3. 构建模型
    print(f"\n[3/5] 构建LSTM+Transformer模型...")
    model = LSTMTransformerModel(
        input_size=n_feat,
        d_model=64,
        n_heads=4,
        d_ff=128,
        d_hidden=64,
        n_classes=N_MODES
    )
    # 打印参数量
    total_p = 0
    all_p   = model.get_all_params()
    for group, pdict in all_p.items():
        gp = sum(v.size for v in pdict.values())
        total_p += gp
        print(f"  {group:8s} 参数量: {gp:,}")
    print(f"  {'总计':8s} 参数量: {total_p:,}")

    # 4. 训练
    print(f"\n[4/5] 开始训练...")
    trainer = Trainer(model, lr=8e-4, batch_size=32)
    history = trainer.train(splits, epochs=80)

    # 5. 评估
    print(f"\n[5/5] 评估与可视化...")
    macro_f1 = evaluate_and_visualize(model, splits, history)

    print(f"\n{'═'*60}")
    print(f"  训练完成！最终测试集 Macro F1 = {macro_f1:.4f}")
    print(f"  所有图表已保存至 {OUT}/")
    print(f"{'═'*60}")