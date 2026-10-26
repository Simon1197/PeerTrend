# Visualise what the 2D-CNN + LSTM model learned, from the artifacts written by
# multi_stock_d2-3-2_newtickers.py when run with CNN2D_SAVE_VIZ=1.
#
# Usage: python visualize_layers.py RUN_DIR TICKER[,TICKER...] [TREND] [DAY]
#   RUN_DIR  the CNN2D_OUT_DIR of the run (contains viz_artifacts/)
#   TREND    'downtrend' or 'uptrend' (default: downtrend)
#   DAY      index of the test day shown in the single-day panels (default: -1, last)
#
# Writes RUN_DIR/viz/{conv,lstm,drift}_<trend>_<ticker>.png and summary_<trend>.txt
#
# Channel-joint runs (CNN2D_JOINT=1, one model per group): pass the whole group
# in the same order it was trained with, e.g. "pld,vici". Channel k / output k
# is ticker k. conv_/lstm_ are written per ticker; the weights are shared, so
# there is one drift_<trend>_group_<first>-<last>.png per group.
import os
import sys
import glob
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['KERAS_BACKEND'] = 'tensorflow'
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

run_dir = sys.argv[1].rstrip('/\\') + '/'
tickers = sys.argv[2].lower().split(',')
trend = sys.argv[3].lower() if len(sys.argv) > 3 else 'downtrend'
day = int(sys.argv[4]) if len(sys.argv) > 4 else -1
ART = run_dir + 'viz_artifacts/'
OUT = run_dir + 'viz/'
os.makedirs(OUT, exist_ok=True)

# Sequential = one hue light->dark; diverging = two hues around a neutral grey.
SEQ = LinearSegmentedColormap.from_list('seq', ['#fcfcfb', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])
DIV = LinearSegmentedColormap.from_list('div', ['#104281', '#3987e5', '#9ec5f4', '#f0efec', '#f4b49a', '#eb6834', '#9c3a12'])
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']
INK, MUTED, GRID = '#0b0b0b', '#898781', '#e1e0d9'
plt.rcParams.update({
    'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb',
    'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': '#52514e', 'text.color': INK,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'font.size': 9, 'axes.titlesize': 10,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.spines.top': False, 'axes.spines.right': False,
})


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def lstm_trace(lstm_layer, seq):
    """Re-run the LSTM in numpy to expose per-step hidden state and gates.
    seq: (steps, features). Keras gate order is i, f, c, o."""
    kernel, recurrent, bias = [np.asarray(w) for w in lstm_layer.get_weights()]
    u = recurrent.shape[0]
    h, c = np.zeros(u), np.zeros(u)
    hs, gi, gf, go = [], [], [], []
    for x in seq:
        z = x @ kernel + h @ recurrent + bias
        i, f, g, o = sigmoid(z[:u]), sigmoid(z[u:2 * u]), np.tanh(z[2 * u:3 * u]), sigmoid(z[3 * u:])
        c = f * c + i * g
        h = o * np.tanh(c)
        hs.append(h); gi.append(i); gf.append(f); go.append(o)
    return np.array(hs), np.array(gi), np.array(gf), np.array(go)


def saliency(model, X, k=0):
    """Mean |d p_k(up) / d input| over samples -> (window days, features, channels)."""
    x = tf.convert_to_tensor(X, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x)
        p = model(x, training=False)[:, k]
    g = tape.gradient(p, x).numpy()
    return np.abs(g).mean(axis=0)


_models = {}
def load(path):
    if path not in _models:
        _models[path] = tf.keras.models.load_model(path)
    return _models[path]


JOINT = os.path.exists(ART + f'{trend}_group_phase1.keras') and \
    not os.path.exists(ART + f'{trend}_{tickers[0]}_phase1.keras')
if JOINT:
    XG = np.stack([np.load(ART + f'{trend}_{t}_data.npz')['X_test'] for t in tickers], axis=3)
    n_ch = load(ART + f'{trend}_group_phase1.keras').input_shape[-1]
    if n_ch != len(tickers):
        sys.exit(f'joint model has {n_ch} channels but {len(tickers)} tickers were given; '
                 'pass the whole group in training order')
    GROUP = f'group_{tickers[0]}-{tickers[-1]}'


def heat(ax, data, cmap, title, vmin=None, vmax=None, xlabel=None, ylabels=None, cbar_label=None):
    im = ax.imshow(data, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabels is not None:
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels(ylabels, fontsize=7)
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    if cbar_label:
        cb.set_label(cbar_label, fontsize=8)
    return im


summary = []
for ticker in tickers:
    d = np.load(ART + f'{trend}_{ticker}_data.npz')
    X, dates, feats, lstm_h, preds = d['X_test'], d['dates'], list(d['features']), d['lstm_h'], d['preds']
    k = tickers.index(ticker) if JOINT else 0       # this ticker's channel / output
    tag = 'group' if JOINT else ticker
    if JOINT:
        preds = preds[:, k]
    Xin = (XG if JOINT else X[..., np.newaxis]).astype(np.float32)
    snaps = sorted(glob.glob(ART + f'{trend}_{tag}_day*.keras'))
    snap_days = [int(os.path.basename(s).split('_day')[1][:3]) for s in snaps]
    phase1 = load(ART + f'{trend}_{tag}_phase1.keras')
    final = load(snaps[-1])
    di = day % len(X)
    x1 = Xin[di:di + 1]
    shared = f' (shared by the {len(tickers)}-ticker group)' if JOINT else ''

    convs = [l for l in final.layers if l.__class__.__name__ == 'Conv2D']
    reshape = [l for l in final.layers if l.__class__.__name__ == 'Reshape'][0]
    lstm = [l for l in final.layers if l.__class__.__name__ == 'LSTM'][0]
    probe = tf.keras.Model(final.inputs, [c.output for c in convs] + [lstm.input, lstm.output])
    *conv_acts, lstm_in, lstm_out = [np.asarray(a)[0] for a in probe(x1, training=False)]

    # ------------------------------------------------------------------ conv
    sal_p1_all, sal_fin_all = saliency(phase1, Xin, k), saliency(final, Xin, k)
    sal_p1, sal_fin = sal_p1_all[..., k], sal_fin_all[..., k]
    ncol = 5 if JOINT else 4
    fig, axes = plt.subplots(2, ncol, figsize=(5.25 * ncol, 9.5),
                             gridspec_kw={'width_ratios': [1.25, 1, 1, 1, 0.9][:ncol]})
    lim = float(np.abs(x1[..., k]).max())
    heat(axes[0, 0], x1[0, :, :, k].T, DIV, f'Input window fed to the model ({dates[di]})', -lim, lim,
         'day in 40-day window (0 = oldest)', feats, 'z-score')
    for j, a in enumerate(conv_acts):
        heat(axes[0, j + 1], a.mean(axis=-1).T, SEQ,
             f'Conv{j + 1} mean activation  {a.shape[0]}x{a.shape[1]}, {a.shape[2]} filters', 0, None,
             'time axis (pooled)', None, 'mean ReLU output')
        axes[0, j + 1].set_ylabel('feature axis (pooled)')
    smax = float(max(sal_p1.max(), sal_fin.max()))
    heat(axes[1, 0], sal_p1.T, SEQ, 'Saliency after Phase 1 (mean |dp/dx| over all test days)', 0, smax,
         'day in 40-day window (0 = oldest)', feats)
    heat(axes[1, 1], sal_fin.T, SEQ, f'Saliency, final model (test day {snap_days[-1]})', 0, smax,
         'day in 40-day window (0 = oldest)', None)
    ax = axes[1, 2]
    per_feat = sal_fin.sum(axis=0) / sal_fin.sum()
    order = np.argsort(per_feat)
    ax.barh([feats[j] for j in order], per_feat[order] * 100, color=SERIES[0], height=0.7)
    ax.set_title('Share of saliency by feature (final)')
    ax.set_xlabel('% of total saliency')
    ax.tick_params(axis='y', labelsize=7)
    ax.grid(axis='x', color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax = axes[1, 3]
    per_day = sal_fin.sum(axis=1) / sal_fin.sum()
    ax.bar(range(len(per_day)), per_day * 100, color=SERIES[0], width=0.8)
    ax.set_title('Share of saliency by day in window (final)')
    ax.set_xlabel('day in 40-day window (0 = oldest)'); ax.set_ylabel('% of total saliency')
    ax.grid(axis='y', color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    if JOINT:
        ax = axes[0, 4]
        per_ch = sal_fin_all.sum(axis=(0, 1)) / sal_fin_all.sum()
        o = np.argsort(per_ch)
        ax.barh([tickers[j].upper() for j in o], per_ch[o] * 100, height=0.7,
                color=[SERIES[1] if j == k else SERIES[0] for j in o])
        ax.set_title(f'Whose inputs drive p(up) of {ticker.upper()} (final)')
        ax.set_xlabel(f'% of total saliency (orange = {ticker.upper()} itself)')
        ax.tick_params(axis='y', labelsize=8)
        ax.grid(axis='x', color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        axes[1, 4].set_visible(False)
    fig.suptitle(f'{ticker.upper()} {trend} - convolution layers{shared}: what they respond to', x=0.01, ha='left',
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT + f'conv_{trend}_{ticker}.png', dpi=130)
    plt.close(fig)

    # ------------------------------------------------------------------ lstm
    hs, gi, gf, go = lstm_trace(lstm, lstm_in)
    check = float(np.abs(hs[-1] - lstm_out).max())
    unit_std = lstm_h.std(axis=0)
    corr = np.array([np.corrcoef(lstm_h[:, j], preds)[0, 1] if unit_std[j] > 1e-8 else 0.0
                     for j in range(lstm_h.shape[1])])
    order = np.argsort(corr)
    fig = plt.figure(figsize=(21, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 0.45, 1.3], width_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[0, 0])
    heat(ax, hs.T[order], DIV, f'LSTM hidden state across its {hs.shape[0]} steps ({dates[di]})', -1, 1,
         'LSTM step', None, 'h')
    ax.set_ylabel(f'{hs.shape[1]} units (sorted by corr. with p(up))')
    ax = fig.add_subplot(gs[0, 1])
    steps = np.arange(hs.shape[0])
    for name, g, col in [('forget gate', gf, SERIES[0]), ('input gate', gi, SERIES[1]), ('output gate', go, SERIES[2])]:
        ax.plot(steps, g.mean(axis=1), color=col, linewidth=2, marker='o', markersize=4, label=name)
        ax.annotate(name, (steps[-1], g.mean(axis=1)[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', fontsize=8, color='#52514e')
    ax.set_ylim(0, 1); ax.set_xlim(-0.3, steps[-1] + 2.6)
    ax.set_title('Mean gate opening per step (0 = closed, 1 = open)')
    ax.set_xlabel('LSTM step'); ax.set_ylabel(f'mean over {hs.shape[1]} units')
    ax.grid(axis='y', color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower left', fontsize=8)
    ax = fig.add_subplot(gs[1, :])
    ax.plot(range(len(preds)), preds, color=SERIES[0], linewidth=2)
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle='--')
    ax.set_xlim(-0.5, len(preds) - 0.5)
    ax.set_title('Predicted p(up) per test day (dashed = 0.5 decision line)')
    ax.set_ylabel('p(up)')
    ax.grid(axis='y', color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax = fig.add_subplot(gs[2, :])
    hl = float(np.abs(lstm_h).max()) or 1.0
    heat(ax, lstm_h.T[order], DIV, 'LSTM output per test day, from the model as it was on that day', -hl, hl,
         f'test day (0 = {dates[0]}, {len(dates) - 1} = {dates[-1]})', None, 'h (final step)')
    ax.set_ylabel(f'{lstm_h.shape[1]} units (same order)')
    fig.suptitle(f'{ticker.upper()} {trend} - LSTM layer{shared}: state inside one prediction, and across the test period',
                 x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT + f'lstm_{trend}_{ticker}.png', dpi=130)
    plt.close(fig)

    # ----------------------------------------------------------------- drift
    groups = {}
    for l in phase1.layers:
        if l.get_weights():
            groups[l.name] = l.__class__.__name__
    base = {l.name: np.concatenate([w.ravel() for w in l.get_weights()]) for l in phase1.layers if l.get_weights()}
    names = [n for n in base if groups[n] != 'BatchNormalization']
    labels, counts = {}, {}
    for n in names:
        counts[groups[n]] = counts.get(groups[n], 0) + 1
        labels[n] = f'{groups[n]} {counts[groups[n]]}'
    drift = {n: [] for n in names}
    for s in snaps:
        m = load(s)
        cur = {l.name: np.concatenate([w.ravel() for w in l.get_weights()]) for l in m.layers if l.get_weights()}
        for n in names:
            drift[n].append(np.linalg.norm(cur[n] - base[n]) / np.linalg.norm(base[n]) * 100)
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.5), sharex=True)
    for ax, n in zip(axes.ravel(), names):
        ax.plot(snap_days, drift[n], color=SERIES[0], linewidth=2, marker='o', markersize=5)
        ax.annotate(f'{drift[n][-1]:.1f}%', (snap_days[-1], drift[n][-1]), xytext=(0, 7),
                    textcoords='offset points', ha='center', fontsize=8, color='#52514e')
        ax.set_title(labels[n]); ax.set_ylim(0, max(max(drift[n]) * 1.25, 1e-6))
        ax.grid(axis='y', color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel('test day of snapshot')
    for ax in axes[:, 0]:
        ax.set_ylabel('% change vs Phase 1')
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    who = ', '.join(t.upper() for t in tickers) if JOINT else ticker.upper()
    fig.suptitle(f'{who} {trend} - how far daily fine-tuning moved each layer\'s weights from Phase 1',
                 x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if not JOINT or k == 0:
        fig.savefig(OUT + f'drift_{trend}_{GROUP if JOINT else ticker}.png', dpi=130)
    plt.close(fig)

    top = np.argsort(per_feat)[::-1][:5]
    lines = [
        f'== {ticker} {trend}  ({len(X)} test days, snapshots at days {snap_days})',
        f'numpy LSTM re-run vs Keras LSTM output, max abs diff: {check:.2e}',
        f'saved per-day p(up) vs final-snapshot p(up) on last day: {preds[-1]:.6f} vs '
        f'{float(np.asarray(final(Xin[-1:], training=False))[0, k]):.6f}',
        'top-5 features by saliency share (final): ' + ', '.join(f'{feats[j]} {per_feat[j] * 100:.1f}%' for j in top),
        f'saliency share of the last 5 days of the window: {per_day[-5:].sum() * 100:.1f}% '
        f'(uniform would be {5 / len(per_day) * 100:.1f}%)',
        f'LSTM units whose output barely varies across test days (std < 0.01): {(unit_std < 0.01).sum()} / {len(unit_std)}',
        f'LSTM units saturated on the shown day (|h| > 0.9 at last step): {(np.abs(hs[-1]) > 0.9).sum()} / {hs.shape[1]}',
        f'mean gates on the shown day: forget {gf.mean():.2f}, input {gi.mean():.2f}, output {go.mean():.2f}',
        f'p(up) range over test days: {preds.min():.3f} .. {preds.max():.3f}, std {preds.std():.3f}',
        'weight change vs Phase 1 at last snapshot: ' + ', '.join(f'{labels[n]} {drift[n][-1]:.1f}%' for n in names),
    ] + ([
        'saliency share by source ticker (final): ' + ', '.join(
            f'{tickers[j]} {per_ch[j] * 100:.1f}%' for j in np.argsort(per_ch)[::-1]),
    ] if JOINT else []) + [
        '',
    ]
    summary += lines
    print('\n'.join(lines))

with open(OUT + f'summary_{trend}.txt', 'a', encoding='utf-8') as f:
    f.write('\n'.join(summary) + '\n')
