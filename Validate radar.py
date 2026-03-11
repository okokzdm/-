"""
雷达信号体制识别 — 完整验证系统
步骤:
  1. 快速重训练模型（保证可复现）
  2. 生成系统性验证集（覆盖所有混叠组合 × 多SNR档）
  3. 逐样本可视化：IQ时域 + STFT时频 + 模型置信度 + 识别结果
  4. 综合统计图：准确率热力图、SNR曲线、漏检/虚警分析
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (f1_score, precision_recall_fscore_support,
                              multilabel_confusion_matrix, hamming_loss)
import warnings, copy, time, os
warnings.filterwarnings('ignore')

# ── 导入自研模块 ──
from radar_dataset2 import (RadarSignalGenerator, FeatureExtractor,
                            MODE_NAMES, MODE_COLORS, N_MODES, build_dataset)
from radar_model import LSTMTransformerModel, Adam

np.random.seed(2025)
OUT = '/mnt/user-data/outputs'
os.makedirs(OUT, exist_ok=True)

# ══════════════════════════════════════════════════════════════
# 0. 快速重训练（含早停，确保模型最优）
# ══════════════════════════════════════════════════════════════
def train_model(n_samples=2500, epochs=55, batch_size=32, lr=8e-4):
    print("=" * 62)
    print("  [Phase 1] 模型训练")
    print("=" * 62)
    splits, seq_len, n_feat = build_dataset(n_samples=n_samples, n_signal=256)
    Xtr, Ytr = splits['train']
    Xv,  Yv  = splits['val']

    model = LSTMTransformerModel(input_size=n_feat, d_model=64,
                                  n_heads=4, d_ff=128, d_hidden=64,
                                  n_classes=N_MODES)
    opts = {k: Adam(lr=lr) for k in ['proj','lstm','tr','head']}
    opts['tr'].lr = lr * 0.5

    def eval_f1(X, Y):
        preds = []
        for s in range(0, len(X), batch_size*2):
            pr = model.forward(X[s:s+batch_size*2], training=False)
            preds.append((pr >= 0.5).astype(int))
        return f1_score(Y[:sum(len(p) for p in preds)],
                        np.vstack(preds), average='macro', zero_division=0)

    best_vf1, best_p, no_imp = 0, None, 0
    t0 = time.time()
    for ep in range(1, epochs+1):
        idx = np.random.permutation(len(Xtr))
        Xtr, Ytr = Xtr[idx], Ytr[idx]
        for s in range(0, len(Xtr), batch_size):
            xb, yb = Xtr[s:s+batch_size], Ytr[s:s+batch_size]
            model.forward(xb, training=True)
            g = model.backward(yb)
            ap = model.get_all_params()
            for k in opts: opts[k].step(ap[k], g[k])
        vf1 = eval_f1(Xv, Yv)
        if ep % 10 == 0 or ep == 1:
            print(f"  Epoch {ep:3d}/{epochs}  val_F1={vf1:.4f}  {time.time()-t0:.0f}s")
        if vf1 > best_vf1:
            best_vf1 = vf1; no_imp = 0
            best_p = copy.deepcopy(model.get_all_params())
        else:
            no_imp += 1
            if no_imp >= 14:
                print(f"  早停 @ Epoch {ep}")
                break

    # 恢复最佳参数
    if best_p:
        for k in model.proj_params: model.proj_params[k] = best_p['proj'][k]
        for k in model.lstm.params:  model.lstm.params[k]  = best_p['lstm'][k]
        for k in model.head_params:  model.head_params[k]  = best_p['head'][k]
        for k, v in best_p['tr'].items():
            if k.startswith('attn_'): model.transformer.attn.params[k[5:]] = v
            else: model.transformer.params[k] = v
    print(f"  ✓ 训练完成  最佳验证F1 = {best_vf1:.4f}\n")
    return model, splits, n_feat


# ══════════════════════════════════════════════════════════════
# 1. 生成系统性验证集
# ══════════════════════════════════════════════════════════════
def build_validation_set(n_feat):
    """
    覆盖所有混叠组合（单/双/三体制）× 4个SNR档位
    返回: samples列表，每项 = {'modes','snr','iq','feat','true_label'}
    """
    print("=" * 62)
    print("  [Phase 2] 生成系统性验证集")
    print("=" * 62)

    gen  = RadarSignalGenerator(N=256)
    feat = FeatureExtractor(N=256)

    single  = [[i] for i in range(N_MODES)]
    doubles = [[i, j] for i in range(N_MODES) for j in range(i+1, N_MODES)]
    triples = [[i,j,k] for i in range(N_MODES)
               for j in range(i+1, N_MODES)
               for k in range(j+1, N_MODES)]
    quads   = [[0,1,2,3],[0,1,4,5],[1,2,3,4],[2,3,4,5],[0,2,4,1]]

    snr_levels = [5, 10, 15, 20]
    reps       = 8     # 每种组合×每个SNR重复次数

    samples = []
    combos  = single + doubles + triples + quads

    for combo in combos:
        for snr_db in snr_levels:
            for _ in range(reps):
                iq, label = gen.generate_mixed(combo, snr_range=(snr_db-0.5, snr_db+0.5))
                x = feat.extract(iq)
                samples.append({
                    'modes'     : combo,
                    'n_modes'   : len(combo),
                    'snr'       : snr_db,
                    'iq'        : iq,
                    'feat'      : x,
                    'true_label': label,
                })

    print(f"  验证样本总数: {len(samples)}")
    print(f"  组合数: 单体制×{len(single)}  双体制×{len(doubles)}  "
          f"三体制×{len(triples)}  四体制×{len(quads)}")
    print(f"  SNR档位: {snr_levels} dB  重复次数: {reps}\n")
    return samples


# ══════════════════════════════════════════════════════════════
# 2. 批量推理
# ══════════════════════════════════════════════════════════════
def run_inference(model, samples, threshold=0.5):
    X = np.array([s['feat'] for s in samples], dtype=np.float32)
    BS = 64
    probs_list = []
    for i in range(0, len(X), BS):
        pr = model.forward(X[i:i+BS], training=False)
        probs_list.append(pr)
    probs = np.vstack(probs_list)
    preds = (probs >= threshold).astype(int)
    for i, s in enumerate(samples):
        s['probs'] = probs[i]
        s['preds'] = preds[i]
    return samples


# ══════════════════════════════════════════════════════════════
# 3. 逐案例可视化（代表性12个案例）
# ══════════════════════════════════════════════════════════════
def plot_case_gallery(samples):
    """选取12个代表性案例：单/双/三/四体制 × 不同SNR，展示识别全过程"""
    print("  绘制案例展示图...")

    # 精心挑选12个案例
    chosen_specs = [
        # (modes, snr_db)  – 单体制
        ([0],    20), ([3],    15), ([5],    10),
        # 双体制
        ([0,1],  20), ([2,4],  15), ([1,5],  10),
        # 三体制
        ([0,1,2],20), ([1,3,5],15), ([2,3,4],10),
        # 四体制
        ([0,1,2,3],20), ([1,2,4,5],15), ([0,3,4,5],10),
    ]

    gen_d  = RadarSignalGenerator(N=256)
    feat_d = FeatureExtractor(N=256)

    cases = []
    for modes, snr in chosen_specs:
        iq, lbl = gen_d.generate_mixed(modes, snr_range=(snr-0.5, snr+0.5))
        xfeat   = feat_d.extract(iq)
        pr      = model.forward(xfeat[np.newaxis], training=False)[0]
        cases.append({'modes': modes, 'snr': snr, 'iq': iq,
                      'feat': xfeat, 'lbl': lbl, 'prob': pr,
                      'pred': (pr >= 0.5).astype(int)})

    rows, cols = 4, 3
    fig = plt.figure(figsize=(22, rows * 6.5))
    fig.patch.set_facecolor('#0D1117')
    fig.suptitle('雷达混叠信号体制识别 — 案例验证展示',
                  fontsize=18, fontweight='bold', color='white', y=0.995)

    outer = gridspec.GridSpec(rows, cols, figure=fig, hspace=0.55, wspace=0.28)

    # 自定义暗色调色板
    plasma_dark = plt.cm.plasma
    mode_labels = ['单体制','双体制混叠','三体制混叠','四体制混叠']

    for idx, case in enumerate(cases):
        row, col = divmod(idx, cols)
        inner = gridspec.GridSpecFromSubplotSpec(
            3, 2, subplot_spec=outer[row, col],
            hspace=0.55, wspace=0.32)

        modes = case['modes']; snr = case['snr']
        iq    = case['iq'];    xfeat = case['feat']
        prob  = case['prob'];  pred  = case['pred']
        lbl   = case['lbl']

        true_set = set(modes)
        pred_set = {i for i in range(N_MODES) if pred[i]}
        correct  = (true_set == pred_set)

        # ── 子图标题 ──
        n_mode_str = mode_labels[len(modes)-1]
        true_str   = '+'.join(MODE_NAMES[m] for m in modes)
        pred_str   = '+'.join(MODE_NAMES[i] for i in range(N_MODES) if pred[i]) or '无'
        status     = '✓ 完全正确' if correct else ('△ 部分正确' if (true_set & pred_set) else '✗ 识别错误')
        s_color    = '#00E676' if correct else ('#FFD740' if (true_set & pred_set) else '#FF5252')

        # 在outer subplot写大标题
        ax_title = fig.add_subplot(outer[row, col])
        ax_title.set_visible(False)
        ax_title.set_title(
            f"[{n_mode_str}]  SNR={snr}dB   {status}\n"
            f"真实: {true_str}\n预测: {pred_str}",
            fontsize=9.5, color=s_color, fontweight='bold',
            loc='left', pad=4)

        # ── (0,0): IQ时域幅度 ──
        ax0 = fig.add_subplot(inner[0, 0])
        ax0.set_facecolor('#161B22')
        t_axis = np.arange(min(220, len(iq)))
        ax0.plot(t_axis, np.abs(iq[:220]), color='#58A6FF', lw=0.9, alpha=0.9)
        ax0.plot(t_axis, np.real(iq[:220]) * 0.35 + 0.5,
                  color='#3FB950', lw=0.6, alpha=0.5, label='I')
        ax0.plot(t_axis, np.imag(iq[:220]) * 0.35 + 0.5,
                  color='#F78166', lw=0.6, alpha=0.5, label='Q')
        ax0.set_ylim(-0.1, 1.4)
        ax0.set_title('IQ时域', fontsize=8.5, color='#8B949E')
        ax0.tick_params(labelsize=6.5, colors='#8B949E')
        for sp in ax0.spines.values(): sp.set_color('#30363D')
        ax0.set_facecolor('#161B22')
        ax0.legend(fontsize=6, loc='upper right',
                   facecolor='#161B22', labelcolor='#8B949E')

        # ── (0,1): 瞬时频率 ──
        ax1 = fig.add_subplot(inner[0, 1])
        ax1.set_facecolor('#161B22')
        phase   = np.angle(iq)
        inst_f  = np.diff(np.unwrap(phase)) / (2 * np.pi) * 1e-3  # kHz
        t2      = np.arange(len(inst_f[:200]))
        ax1.plot(t2, inst_f[:200], color='#E3B341', lw=0.85, alpha=0.85)
        ax1.set_title('瞬时频率 (kHz)', fontsize=8.5, color='#8B949E')
        ax1.tick_params(labelsize=6.5, colors='#8B949E')
        for sp in ax1.spines.values(): sp.set_color('#30363D')

        # ── (1, 0:2): STFT时频图 ──
        ax2 = fig.add_subplot(inner[1, :])
        ax2.set_facecolor('#161B22')
        im = ax2.imshow(xfeat.T, aspect='auto', origin='lower',
                         cmap='inferno', interpolation='bilinear',
                         vmin=0, vmax=0.85)
        ax2.set_title('STFT 时频图', fontsize=8.5, color='#8B949E')
        ax2.set_xlabel('时间步', fontsize=7.5, color='#8B949E')
        ax2.set_ylabel('频率bins', fontsize=7.5, color='#8B949E')
        ax2.tick_params(labelsize=6.5, colors='#8B949E')
        for sp in ax2.spines.values(): sp.set_color('#30363D')
        plt.colorbar(im, ax=ax2, fraction=0.03, pad=0.02)

        # ── (2, 0:2): 置信度柱状图 ──
        ax3 = fig.add_subplot(inner[2, :])
        ax3.set_facecolor('#161B22')
        bar_colors = []
        for i in range(N_MODES):
            if lbl[i] == 1 and pred[i] == 1:
                bar_colors.append('#00E676')   # 命中
            elif lbl[i] == 1 and pred[i] == 0:
                bar_colors.append('#FF5252')   # 漏检
            elif lbl[i] == 0 and pred[i] == 1:
                bar_colors.append('#FFD740')   # 虚警
            else:
                bar_colors.append('#21262D')   # 正确背景

        bars = ax3.bar(MODE_NAMES, prob, color=bar_colors,
                        edgecolor='#30363D', linewidth=0.8, width=0.65)
        ax3.axhline(0.5, ls='--', color='#F0F6FC', lw=1.2, alpha=0.6)
        ax3.set_ylim(0, 1.12)
        ax3.set_ylabel('置信度', fontsize=8, color='#8B949E')
        ax3.tick_params(labelsize=7.5, colors='#8B949E')
        for sp in ax3.spines.values(): sp.set_color('#30363D')
        ax3.set_facecolor('#161B22')

        # 数值标注
        for bar, p in zip(bars, prob):
            ax3.text(bar.get_x() + bar.get_width()/2, p + 0.03,
                      f'{p:.2f}', ha='center', va='bottom',
                      fontsize=7, color='#C9D1D9')

        # 图例
        legend_patches = [
            mpatches.Patch(color='#00E676', label='命中'),
            mpatches.Patch(color='#FF5252', label='漏检'),
            mpatches.Patch(color='#FFD740', label='虚警'),
        ]
        ax3.legend(handles=legend_patches, fontsize=7, loc='upper right',
                   facecolor='#161B22', labelcolor='#C9D1D9', framealpha=0.6)

    plt.savefig(f'{OUT}/V1_case_gallery.png', dpi=150, bbox_inches='tight',
                facecolor='#0D1117')
    plt.close()
    print("  ✓ V1_case_gallery.png")


# ══════════════════════════════════════════════════════════════
# 4. 统计综合分析图
# ══════════════════════════════════════════════════════════════
def plot_statistics(samples):
    print("  绘制统计分析图...")

    # ── 基础指标 ──
    yt    = np.array([s['true_label'] for s in samples])
    yp    = np.array([s['preds']      for s in samples])
    yprob = np.array([s['probs']      for s in samples])
    snrs  = np.array([s['snr']        for s in samples])
    n_ms  = np.array([s['n_modes']    for s in samples])

    # ── [图A] SNR × 体制数 准确率热力图 ──
    snr_levels  = sorted(set(snrs.tolist()))
    mode_counts = sorted(set(n_ms.tolist()))

    heatmap = np.zeros((len(snr_levels), len(mode_counts)))
    counts  = np.zeros_like(heatmap)

    for i, snr in enumerate(snr_levels):
        for j, nc in enumerate(mode_counts):
            mask = (snrs == snr) & (n_ms == nc)
            if mask.sum() > 0:
                f1 = f1_score(yt[mask], yp[mask],
                               average='macro', zero_division=0)
                heatmap[i, j] = f1
                counts[i, j]  = mask.sum()

    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    fig.patch.set_facecolor('#0D1117')
    fig.suptitle('LSTM+Transformer 雷达体制识别 — 系统验证分析',
                  fontsize=17, fontweight='bold', color='white', y=0.98)
    for ax in axes.flat:
        ax.set_facecolor('#161B22')
        for sp in ax.spines.values(): sp.set_color('#30363D')

    # ── A: 热力图 ──
    ax = axes[0, 0]
    cmap_custom = LinearSegmentedColormap.from_list(
        'custom', ['#FF3B30','#FF9500','#FFD60A','#30D158'])
    im = ax.imshow(heatmap, cmap=cmap_custom, vmin=0, vmax=1,
                    aspect='auto', interpolation='nearest')
    ax.set_xticks(range(len(mode_counts)))
    ax.set_xticklabels([f'{n}体制' for n in mode_counts],
                        color='#C9D1D9', fontsize=10)
    ax.set_yticks(range(len(snr_levels)))
    ax.set_yticklabels([f'{s} dB' for s in snr_levels],
                        color='#C9D1D9', fontsize=10)
    ax.set_title('Macro-F1 热力图 (SNR × 混叠体制数)',
                  color='white', fontsize=12, fontweight='bold')
    for i in range(len(snr_levels)):
        for j in range(len(mode_counts)):
            v = heatmap[i, j]
            ax.text(j, i, f'{v:.2f}\n(n={int(counts[i,j])})',
                     ha='center', va='center', fontsize=8.5,
                     color='black' if v > 0.6 else 'white', fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ── B: 每种体制的准确率柱状图 ──
    ax = axes[0, 1]
    prec, rec, f1s, _ = precision_recall_fscore_support(yt, yp, zero_division=0)
    x_pos = np.arange(N_MODES)
    w = 0.28
    b1 = ax.bar(x_pos - w, prec, w, label='Precision',
                 color='#58A6FF', alpha=0.9, edgecolor='#1F6FEB')
    b2 = ax.bar(x_pos,     rec,  w, label='Recall',
                 color='#3FB950', alpha=0.9, edgecolor='#238636')
    b3 = ax.bar(x_pos + w, f1s,  w, label='F1-Score',
                 color='#F78166', alpha=0.9, edgecolor='#DA3633')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(MODE_NAMES, color='#C9D1D9', fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel('Score', color='#C9D1D9', fontsize=11)
    ax.set_title('各体制识别指标 (Precision / Recall / F1)',
                  color='white', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9.5, facecolor='#161B22', labelcolor='#C9D1D9')
    ax.tick_params(colors='#8B949E')
    ax.axhline(0.9, ls='--', color='#F0F6FC', alpha=0.3)
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+0.01,
                     f'{h:.2f}', ha='center', va='bottom',
                     fontsize=7.5, color='#8B949E')

    # ── C: SNR 鲁棒性曲线（按体制数分层） ──
    ax = axes[0, 2]
    line_colors = ['#58A6FF', '#3FB950', '#F78166', '#E3B341']
    for ni, nc in enumerate(mode_counts):
        f1_snr = []
        for snr in snr_levels:
            mask = (snrs == snr) & (n_ms == nc)
            if mask.sum() > 0:
                f1_snr.append(f1_score(yt[mask], yp[mask],
                                        average='macro', zero_division=0))
            else:
                f1_snr.append(0)
        ax.plot(snr_levels, f1_snr, 'o-',
                 color=line_colors[ni], lw=2.5, markersize=8,
                 markerfacecolor='#0D1117', markeredgewidth=2.5,
                 label=f'{nc}体制混叠')
    ax.axhline(0.85, ls='--', color='#F0F6FC', alpha=0.4, lw=1.2)
    ax.set_xlabel('SNR (dB)', color='#C9D1D9', fontsize=11)
    ax.set_ylabel('Macro F1', color='#C9D1D9', fontsize=11)
    ax.set_title('SNR鲁棒性（按混叠体制数分层）',
                  color='white', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9.5, facecolor='#161B22', labelcolor='#C9D1D9')
    ax.tick_params(colors='#8B949E')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.15, color='#8B949E')

    # ── D: 多标签混淆矩阵（汇总所有体制） ──
    ax = axes[1, 0]
    mcm = multilabel_confusion_matrix(yt, yp)
    # 计算 TP/FP/FN/TN 汇总
    tp = np.array([mcm[i][1,1] for i in range(N_MODES)])
    fp = np.array([mcm[i][0,1] for i in range(N_MODES)])
    fn = np.array([mcm[i][1,0] for i in range(N_MODES)])
    tn = np.array([mcm[i][0,0] for i in range(N_MODES)])

    x_pos = np.arange(N_MODES)
    w = 0.2
    ax.bar(x_pos - 1.5*w, tp, w, label='TP (命中)',    color='#3FB950', alpha=0.9)
    ax.bar(x_pos - 0.5*w, tn, w, label='TN (正确拒绝)', color='#58A6FF', alpha=0.9)
    ax.bar(x_pos + 0.5*w, fp, w, label='FP (虚警)',    color='#FFD740', alpha=0.9)
    ax.bar(x_pos + 1.5*w, fn, w, label='FN (漏检)',    color='#FF5252', alpha=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(MODE_NAMES, color='#C9D1D9', fontsize=10)
    ax.set_ylabel('样本数', color='#C9D1D9', fontsize=11)
    ax.set_title('TP / TN / FP / FN 详细统计',
                  color='white', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, facecolor='#161B22', labelcolor='#C9D1D9')
    ax.tick_params(colors='#8B949E')

    # ── E: 置信度分布（正样本 vs 负样本） ──
    ax = axes[1, 1]
    for i, (name, color) in enumerate(zip(MODE_NAMES, MODE_COLORS)):
        pos_probs = yprob[:, i][yt[:, i] == 1]
        neg_probs = yprob[:, i][yt[:, i] == 0]
        # 用小提琴图
        parts = ax.violinplot([neg_probs, pos_probs],
                               positions=[i*2, i*2+0.8],
                               widths=0.65, showmedians=True,
                               showextrema=False)
        for pc in parts['bodies']:
            pc.set_facecolor(color)
            pc.set_alpha(0.6)
        parts['cmedians'].set_colors('#F0F6FC')
        parts['cmedians'].set_linewidth(2)

    ax.axhline(0.5, ls='--', color='#F0F6FC', alpha=0.5, lw=1.5, label='决策阈值')
    ax.set_xticks([i*2+0.4 for i in range(N_MODES)])
    ax.set_xticklabels(MODE_NAMES, color='#C9D1D9', fontsize=9.5)
    ax.set_ylabel('置信度概率', color='#C9D1D9', fontsize=11)
    ax.set_title('置信度分布（负样本↔正样本）',
                  color='white', fontsize=12, fontweight='bold')
    ax.set_ylim(-0.05, 1.1)
    ax.tick_params(colors='#8B949E')
    ax.legend(fontsize=9.5, facecolor='#161B22', labelcolor='#C9D1D9')
    ax.text(0.98, 0.02, '左=负样本  右=正样本',
             transform=ax.transAxes, ha='right', va='bottom',
             fontsize=8, color='#8B949E', style='italic')

    # ── F: 综合评分仪表盘 ──
    ax = axes[1, 2]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis('off')

    hl         = hamming_loss(yt, yp)
    macro_f1   = f1_score(yt, yp, average='macro',  zero_division=0)
    micro_f1   = f1_score(yt, yp, average='micro',  zero_division=0)
    exact_acc  = float(np.all(yt == yp, axis=1).mean())
    subset_acc = float(np.any((yt == 1) & (yp == 1), axis=1).mean())

    # 整体准确率（每个样本只要预测完全正确才算对）
    metrics = [
        ('Macro F1',       macro_f1,   '#3FB950'),
        ('Micro F1',       micro_f1,   '#58A6FF'),
        ('精确子集准确率',  exact_acc,  '#F78166'),
        ('部分命中率',      subset_acc, '#E3B341'),
        ('1 - Hamming',    1 - hl,     '#BC8CFF'),
    ]

    ax.text(5, 9.3, '综合性能仪表盘', ha='center', va='center',
             fontsize=14, fontweight='bold', color='white')
    ax.text(5, 8.6, f'验证集共 {len(samples)} 个样本',
             ha='center', fontsize=10, color='#8B949E')

    for idx_m, (name, val, clr) in enumerate(metrics):
        y_base = 7.5 - idx_m * 1.4
        # 背景条
        ax.barh(y_base, 8, left=1, height=0.6,
                 color='#21262D', zorder=1)
        # 值条
        ax.barh(y_base, 8 * val, left=1, height=0.6,
                 color=clr, alpha=0.85, zorder=2)
        ax.text(0.7, y_base, name, ha='right', va='center',
                 fontsize=9.5, color='#C9D1D9')
        ax.text(9.4, y_base, f'{val:.4f}',
                 ha='left', va='center', fontsize=10,
                 color=clr, fontweight='bold')
        # 刻度
        for tick in [0.25, 0.5, 0.75, 1.0]:
            ax.axvline(1 + 8*tick, ymin=0, ymax=1,
                        color='#30363D', lw=0.5, zorder=0)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(f'{OUT}/V2_statistics.png', dpi=150, bbox_inches='tight',
                facecolor='#0D1117')
    plt.close()
    print("  ✓ V2_statistics.png")
    return macro_f1, micro_f1, exact_acc, hl


# ══════════════════════════════════════════════════════════════
# 5. 难例分析（漏检 & 虚警）
# ══════════════════════════════════════════════════════════════
def plot_error_analysis(samples):
    print("  绘制错误分析图...")

    gen_d  = RadarSignalGenerator(N=256)
    feat_d = FeatureExtractor(N=256)

    # 找出典型错误样本
    miss_cases  = []   # 漏检
    false_cases = []   # 虚警
    for s in samples:
        true_set = set(np.where(s['true_label'])[0])
        pred_set = set(np.where(s['preds'])[0])
        miss  = true_set - pred_set   # 漏检
        false = pred_set - true_set   # 虚警
        if miss:
            miss_cases.append({**s, 'miss': miss, 'false': false})
        if false and not miss:
            false_cases.append({**s, 'miss': miss, 'false': false})

    print(f"  漏检样本数: {len(miss_cases)}  虚警样本数: {len(false_cases)}")

    # 最多展示 8 个错误案例
    error_cases = (miss_cases[:5] + false_cases[:3])[:8]
    if len(error_cases) == 0:
        print("  模型无明显错误案例（准确率极高！）")
        # 生成一个说明图
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#0D1117')
        ax.set_facecolor('#161B22'); ax.axis('off')
        ax.text(0.5, 0.6, '🎉 无明显识别错误',
                 ha='center', va='center', fontsize=22,
                 color='#3FB950', fontweight='bold', transform=ax.transAxes)
        ax.text(0.5, 0.4, '模型在当前验证集上实现了极高准确率',
                 ha='center', va='center', fontsize=14,
                 color='#8B949E', transform=ax.transAxes)
        plt.savefig(f'{OUT}/V3_error_analysis.png', dpi=120,
                     bbox_inches='tight', facecolor='#0D1117')
        plt.close()
        print("  ✓ V3_error_analysis.png")
        return

    n = len(error_cases)
    fig, axes = plt.subplots(n, 3, figsize=(18, n * 3.6))
    fig.patch.set_facecolor('#0D1117')
    fig.suptitle('错误案例深度分析（漏检 & 虚警）',
                  fontsize=15, fontweight='bold', color='white', y=0.99)
    if n == 1: axes = axes[np.newaxis]

    for i, case in enumerate(error_cases):
        iq     = case['iq']; xf = case['feat']
        prob   = case['probs']; pred = case['preds']
        miss   = case.get('miss', set())
        false  = case.get('false', set())
        modes  = case['modes']; snr = case['snr']

        for ax in axes[i]:
            ax.set_facecolor('#161B22')
            for sp in ax.spines.values(): sp.set_color('#30363D')

        # 时域
        axes[i,0].plot(np.abs(iq[:200]), color='#58A6FF', lw=1)
        axes[i,0].set_title(
            f"真实体制: {'+'.join(MODE_NAMES[m] for m in modes)}  SNR={snr}dB",
            color='#C9D1D9', fontsize=9.5)
        axes[i,0].set_ylabel('幅度', color='#8B949E', fontsize=9)
        axes[i,0].tick_params(colors='#8B949E', labelsize=7)

        # 时频图
        axes[i,1].imshow(xf.T, aspect='auto', origin='lower',
                           cmap='inferno', interpolation='bilinear')
        axes[i,1].set_title('STFT时频图', color='#C9D1D9', fontsize=9.5)
        axes[i,1].tick_params(colors='#8B949E', labelsize=7)

        # 置信度 + 错误标注
        bar_colors = []
        for j in range(N_MODES):
            if case['true_label'][j]==1 and pred[j]==1:
                bar_colors.append('#3FB950')
            elif case['true_label'][j]==1 and pred[j]==0:
                bar_colors.append('#FF5252')
            elif case['true_label'][j]==0 and pred[j]==1:
                bar_colors.append('#FFD740')
            else:
                bar_colors.append('#21262D')

        bars = axes[i,2].bar(MODE_NAMES, prob, color=bar_colors,
                              edgecolor='#30363D', width=0.65)
        axes[i,2].axhline(0.5, ls='--', color='white', lw=1.2, alpha=0.5)
        axes[i,2].set_ylim(0, 1.15)
        axes[i,2].tick_params(colors='#8B949E', labelsize=8)
        axes[i,2].set_ylabel('置信度', color='#8B949E', fontsize=9)

        err_str_parts = []
        if miss:  err_str_parts.append(f"漏检: {','.join(MODE_NAMES[m] for m in miss)}")
        if false: err_str_parts.append(f"虚警: {','.join(MODE_NAMES[m] for m in false)}")
        axes[i,2].set_title('  '.join(err_str_parts), color='#FFD740', fontsize=9.5)

        for bar, p in zip(bars, prob):
            axes[i,2].text(bar.get_x()+bar.get_width()/2, p+0.03,
                            f'{p:.2f}', ha='center', fontsize=7, color='#C9D1D9')

    # 图例
    legend_items = [
        mpatches.Patch(color='#3FB950', label='命中 (TP)'),
        mpatches.Patch(color='#FF5252', label='漏检 (FN)'),
        mpatches.Patch(color='#FFD740', label='虚警 (FP)'),
        mpatches.Patch(color='#21262D', label='正确拒绝 (TN)'),
    ]
    fig.legend(handles=legend_items, loc='lower center', ncol=4,
               fontsize=10, facecolor='#161B22', labelcolor='#C9D1D9',
               bbox_to_anchor=(0.5, 0.005), framealpha=0.9)

    plt.tight_layout(rect=[0, 0.04, 1, 0.98])
    plt.savefig(f'{OUT}/V3_error_analysis.png', dpi=150,
                bbox_inches='tight', facecolor='#0D1117')
    plt.close()
    print("  ✓ V3_error_analysis.png")


# ══════════════════════════════════════════════════════════════
# 6. 阈值敏感性分析
# ══════════════════════════════════════════════════════════════
def plot_threshold_analysis(samples):
    print("  绘制阈值敏感性分析图...")
    yt    = np.array([s['true_label'] for s in samples])
    yprob = np.array([s['probs']      for s in samples])

    thresholds = np.linspace(0.1, 0.9, 40)
    metrics = {'macro_f1': [], 'micro_f1': [], 'hamming': [], 'exact': []}

    for thr in thresholds:
        yp = (yprob >= thr).astype(int)
        metrics['macro_f1'].append(f1_score(yt, yp, average='macro',  zero_division=0))
        metrics['micro_f1'].append(f1_score(yt, yp, average='micro',  zero_division=0))
        metrics['hamming'].append(hamming_loss(yt, yp))
        metrics['exact'].append(float(np.all(yt == yp, axis=1).mean()))

    # 最佳阈值
    best_thr_idx = np.argmax(metrics['macro_f1'])
    best_thr     = thresholds[best_thr_idx]
    best_f1      = metrics['macro_f1'][best_thr_idx]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#0D1117')
    fig.suptitle('决策阈值敏感性分析',
                  fontsize=15, fontweight='bold', color='white')
    for ax in axes:
        ax.set_facecolor('#161B22')
        for sp in ax.spines.values(): sp.set_color('#30363D')
        ax.tick_params(colors='#8B949E')
        ax.grid(True, alpha=0.12, color='#8B949E')

    ax = axes[0]
    ax.plot(thresholds, metrics['macro_f1'], color='#3FB950', lw=2.5, label='Macro F1')
    ax.plot(thresholds, metrics['micro_f1'], color='#58A6FF', lw=2.5, label='Micro F1')
    ax.plot(thresholds, metrics['exact'],    color='#F78166', lw=2.5, label='精确子集准确率')
    ax.axvline(best_thr, ls='--', color='#FFD740', lw=2,
                label=f'最佳阈值 {best_thr:.2f} (F1={best_f1:.3f})')
    ax.axvline(0.5, ls=':', color='#F0F6FC', lw=1.5, alpha=0.5, label='默认阈值 0.5')
    ax.set_xlabel('决策阈值', color='#C9D1D9', fontsize=12)
    ax.set_ylabel('F1 / 准确率', color='#C9D1D9', fontsize=12)
    ax.set_title('F1分数 vs 阈值', color='white', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9.5, facecolor='#161B22', labelcolor='#C9D1D9')
    ax.set_ylim(0, 1.05)

    ax = axes[1]
    ax.plot(thresholds, metrics['hamming'], color='#FF5252', lw=2.5, label='Hamming Loss')
    ax.axvline(best_thr, ls='--', color='#FFD740', lw=2, label=f'最佳阈值 {best_thr:.2f}')
    ax.set_xlabel('决策阈值', color='#C9D1D9', fontsize=12)
    ax.set_ylabel('Hamming Loss', color='#C9D1D9', fontsize=12)
    ax.set_title('Hamming Loss vs 阈值', color='white', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9.5, facecolor='#161B22', labelcolor='#C9D1D9')

    plt.tight_layout()
    plt.savefig(f'{OUT}/V4_threshold_analysis.png', dpi=150,
                bbox_inches='tight', facecolor='#0D1117')
    plt.close()
    print("  ✓ V4_threshold_analysis.png")
    return best_thr, best_f1


# ══════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    t_total = time.time()

    # 阶段1: 训练
    model, splits, n_feat = train_model(n_samples=2500, epochs=55)

    # 阶段2: 生成系统验证集
    samples = build_validation_set(n_feat)

    # 阶段3: 推理
    print("=" * 62)
    print("  [Phase 3] 批量推理")
    print("=" * 62)
    samples = run_inference(model, samples, threshold=0.5)
    yt = np.array([s['true_label'] for s in samples])
    yp = np.array([s['preds'] for s in samples])
    init_f1 = f1_score(yt, yp, average='macro', zero_division=0)
    init_hl  = hamming_loss(yt, yp)
    print(f"  推理完成  初始(thr=0.5) Macro-F1={init_f1:.4f}  Hamming={init_hl:.4f}\n")

    # 阶段4: 可视化
    print("=" * 62)
    print("  [Phase 4] 生成验证图表")
    print("=" * 62)
    plot_case_gallery(samples)
    macro_f1, micro_f1, exact_acc, hl = plot_statistics(samples)
    plot_error_analysis(samples)
    best_thr, best_f1 = plot_threshold_analysis(samples)

    # 最终汇总
    print()
    print("=" * 62)
    print("  验证完成 — 最终结果汇总")
    print("=" * 62)
    print(f"  验证样本总数  : {len(samples)}")
    print(f"  Macro F1      : {macro_f1:.4f}")
    print(f"  Micro F1      : {micro_f1:.4f}")
    print(f"  精确子集准确率: {exact_acc:.4f}  （完全正确识别所有体制）")
    print(f"  Hamming Loss  : {hl:.4f}")
    print(f"  最佳决策阈值  : {best_thr:.2f}  (Macro-F1={best_f1:.4f})")
    print(f"  总耗时        : {time.time()-t_total:.0f}s")
    print(f"  图表已保存至  : {OUT}/V1~V4_*.png")
    print("=" * 62)