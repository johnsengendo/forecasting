# Federated learning for LTE base station traffic forecasting
# Data: real LTE PDCCH measurements from 3 base stations in Barcelona (CTTC)
# https://github.com/vperifan/Federated-Time-Series-Forecasting
#
# usage:
#   pip install torch pandas numpy matplotlib
#   python fl_traffic_forecasting.py            (full run, around 40 min on CPU)
#   python fl_traffic_forecasting.py --quick    (short test run)
#
# results are saved in a new folder results_<date_time> next to this script

import os, sys, json, copy, time, argparse, subprocess, urllib.request
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

torch.set_num_threads(2)

# settings
REPO = 'https://github.com/vperifan/Federated-Time-Series-Forecasting'
RAW_URL = 'https://raw.githubusercontent.com/vperifan/Federated-Time-Series-Forecasting/main/dataset/'
CLIENTS = ['ElBorn', 'LesCorts', 'PobleSec']
FEATS = ['down', 'up', 'rnti_count', 'mcs_down', 'mcs_down_var', 'mcs_up', 'mcs_up_var',
         'rb_down', 'rb_down_var', 'rb_up', 'rb_up_var']
LOG_FEATS = ['down', 'up', 'rnti_count', 'rb_down', 'rb_down_var', 'rb_up', 'rb_up_var',
             'mcs_down_var', 'mcs_up_var']
TARGETS = ['down', 'up']
W = 10            # input window, 10 samples = 20 min
VAL_FRAC = 0.15   # last part of train used for validation
LR = 1e-3


# fetching data
def fetch_data(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    files = [f'{c}{s}.csv' for c in CLIENTS for s in ['', '_test']]
    missing = [f for f in files if not os.path.exists(os.path.join(data_dir, f))]
    if not missing:
        print('data already downloaded')
        return
    try:
        for f in missing:
            print('downloading', f)
            urllib.request.urlretrieve(RAW_URL + f, os.path.join(data_dir, f))
    except Exception as e:
        # direct download failed, try git clone instead
        print('download failed (%s), trying git clone' % e)
        tmp = data_dir + '_repo'
        if not os.path.exists(tmp):
            subprocess.run(['git', 'clone', '--depth', '1', REPO, tmp], check=True)
        for f in files:
            src = os.path.join(tmp, 'dataset', f)
            with open(src, 'rb') as a, open(os.path.join(data_dir, f), 'wb') as b:
                b.write(a.read())


# pre-processing
# each base station is one client, it keeps its data and its scaler locally
class Client:
    def __init__(self, name, data_dir):
        self.name = name
        tr = pd.read_csv(f'{data_dir}/{name}.csv')
        te = pd.read_csv(f'{data_dir}/{name}_test.csv')

        # some rows are missing because of decoding errors, fill with last known value
        full = pd.concat([tr, te]).reset_index(drop=True)
        full[FEATS] = full[FEATS].ffill().bfill()
        tr, te = full.iloc[:len(tr)], full.iloc[len(tr):]

        # time ordered split: train / val / test
        n_val = int(len(tr) * VAL_FRAC)
        tr_part = tr.iloc[:-n_val]
        va_part = tr.iloc[-n_val - W:]
        te_part = pd.concat([tr.iloc[-W:], te])

        self.train = self.make_windows(self.scale(tr_part, fit=True), tr_part)
        self.val = self.make_windows(self.scale(va_part), va_part)
        self.test = self.make_windows(self.scale(te_part), te_part)
        self.n = len(self.train[0])

    def scale(self, df, fit=False):
        x = df[FEATS].astype(float).copy()
        for c in LOG_FEATS:
            x[c] = np.log1p(x[c].clip(lower=0))
        x = x.values
        if fit:
            self.mu, self.sd = x.mean(0), x.std(0) + 1e-8
        return (x - self.mu) / self.sd

    def make_windows(self, X, df):
        raw = df[TARGETS].values.astype(float)
        idx = np.arange(W, len(X))
        xs = np.stack([X[i - W:i] for i in idx])
        ys = X[idx][:, :2]
        # returns inputs, scaled targets, real targets, last real value (for persistence)
        return (torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32),
                raw[idx], raw[idx - 1])

    def inverse(self, y):
        # back from scaled log values to real traffic
        return np.expm1(y * self.sd[:2] + self.mu[:2])


# model
class LSTMForecaster(nn.Module):
    def __init__(self, n_in=len(FEATS), h=64, n_out=2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, n_out))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def get_vec(m):
    return torch.cat([p.data.view(-1) for p in m.parameters()])


def set_vec(m, v):
    i = 0
    for p in m.parameters():
        n = p.numel()
        p.data.copy_(v[i:i + n].view_as(p))
        i += n


# training and evaluation
def train_local(model, data, epochs, lr, rng, bs=128, prox_mu=0.0):
    X, Y = data[0], data[1]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.HuberLoss(delta=1.0)
    w0 = [p.detach().clone() for p in model.parameters()] if prox_mu > 0 else None
    model.train()
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(X)))
        for b in range(0, len(X), bs):
            ix = perm[b:b + bs]
            loss = loss_fn(model(X[ix]), Y[ix])
            if prox_mu > 0:
                # fedprox term, keeps local model close to the global one
                loss = loss + prox_mu / 2 * sum(((p - q) ** 2).sum() for p, q in zip(model.parameters(), w0))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


def error_metrics(pred, y_raw):
    out = {}
    for j, t in enumerate(TARGETS):
        err = pred[:, j] - y_raw[:, j]
        out[f'{t}_MAE_Mb'] = float(np.abs(err).mean() / 1e6)
        out[f'{t}_RMSE_Mb'] = float(np.sqrt((err ** 2).mean()) / 1e6)
        out[f'{t}_NRMSE'] = float(np.sqrt((err ** 2).mean()) / y_raw[:, j].mean())
    return out


@torch.no_grad()
def evaluate(model, c, split):
    X, Y, y_raw, _ = getattr(c, split)
    model.eval()
    p = model(X).numpy()
    out = error_metrics(c.inverse(p), y_raw)
    out['scaled_mse'] = float(((p - Y.numpy()) ** 2).mean())
    return out


def persistence(c):
    _, _, y_raw, last = c.test
    return error_metrics(last, y_raw)


# update compression (quantization and top-k)
class Compressor:
    def __init__(self, kind='none', k_frac=0.1, bits=8, rng=None):
        self.kind, self.k_frac, self.bits, self.rng = kind, k_frac, bits, rng
        self.residual = {}   # error feedback memory, one per client

    def __call__(self, cid, d):
        n = d.numel()
        if self.kind == 'none':
            return d, 32 * n
        if self.kind == 'quant':
            # stochastic uniform quantization
            levels = 2 ** self.bits - 1
            lo, hi = d.min(), d.max()
            step = (hi - lo).clamp_min(1e-12) / levels
            q = (d - lo) / step
            fl = torch.floor(q)
            u = torch.from_numpy(self.rng.random(n).astype(np.float32))
            q = fl + (u < (q - fl)).float()
            return q * step + lo, self.bits * n + 64
        if self.kind == 'topk':
            # keep largest k values, the rest is added to next round
            d = d + self.residual.get(cid, torch.zeros_like(d))
            k = max(1, int(self.k_frac * n))
            idx = torch.topk(d.abs(), k).indices
            out = torch.zeros_like(d)
            out[idx] = d[idx]
            self.residual[cid] = d - out
            return out, k * (32 + int(np.ceil(np.log2(n))))
        raise ValueError(self.kind)


# training methods
def run_local(clients, seed, epochs):
    res = {}
    for c in clients:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        m = LSTMForecaster()
        best, best_v = None, 1e9
        for _ in range(epochs):
            train_local(m, c.train, 1, LR, rng)
            v = evaluate(m, c, 'val')['scaled_mse']
            if v < best_v:
                best_v, best = v, copy.deepcopy(m)
        res[c.name] = evaluate(best, c, 'test')
    return res, 0, None


def run_central(clients, seed, epochs):
    # all data on one server, not private, used only as a reference
    X = torch.cat([c.train[0] for c in clients])
    Y = torch.cat([c.train[1] for c in clients])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = LSTMForecaster()
    best, best_v = None, 1e9
    for _ in range(epochs):
        train_local(m, (X, Y), 1, LR, rng)
        v = np.mean([evaluate(m, c, 'val')['scaled_mse'] for c in clients])
        if v < best_v:
            best_v, best = v, copy.deepcopy(m)
    raw_bits = sum((c.n + W) * len(FEATS) * 32 for c in clients)   # cost of sending the raw data once
    return {c.name: evaluate(best, c, 'test') for c in clients}, raw_bits, None


def personalize(glob, c, rng, max_epochs=10, lr=5e-4):
    # fine tune the global model on local data, pick epoch on validation
    m = copy.deepcopy(glob)
    best, best_v = copy.deepcopy(m), evaluate(m, c, 'val')['scaled_mse']
    for _ in range(max_epochs):
        train_local(m, c.train, 1, lr, rng)
        v = evaluate(m, c, 'val')['scaled_mse']
        if v < best_v:
            best_v, best = v, copy.deepcopy(m)
    return best


def run_fed(clients, seed, rounds, prox_mu=0.0, comp='none', k_frac=0.1, bits=8, finetune=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    glob = LSTMForecaster()
    gv = get_vec(glob)
    compressor = Compressor(comp, k_frac, bits, rng)
    wts = np.array([c.n for c in clients], dtype=float)
    wts /= wts.sum()
    local = LSTMForecaster()
    up_bits, best, best_v, curve = 0, None, 1e9, []

    for r in range(rounds):
        agg = torch.zeros_like(gv)
        for i, c in enumerate(clients):
            # each client starts from the global model and trains one epoch
            set_vec(local, gv)
            train_local(local, c.train, 1, LR, rng, prox_mu=prox_mu)
            delta = get_vec(local) - gv
            dhat, b = compressor(i, delta)
            up_bits += b
            agg += wts[i] * dhat
        # server side averaging
        gv = gv + agg
        set_vec(glob, gv)
        v = float(sum(wts[i] * evaluate(glob, c, 'val')['scaled_mse'] for i, c in enumerate(clients)))
        curve.append({'round': r + 1, 'val_mse': v, 'uplink_MB': up_bits / 8e6})
        if v < best_v:
            best_v, best = v, copy.deepcopy(glob)

    if finetune:
        models = {c.name: personalize(best, c, rng) for c in clients}
    else:
        models = {c.name: best for c in clients}
    res = {c.name: evaluate(models[c.name], c, 'test') for c in clients}
    return res, up_bits, {'curve': curve, 'global': best, 'models': models}


# generating results
def make_tables(df, order, out):
    m = ['down_MAE_Mb', 'up_MAE_Mb', 'down_NRMSE', 'up_NRMSE', 'down_RMSE_Mb', 'up_RMSE_Mb']
    per_seed = df.groupby(['method', 'seed'])[m + ['comm_MB']].mean().reset_index()
    g = per_seed.groupby('method')
    summ = pd.concat([g[m + ['comm_MB']].mean().add_suffix('_mean'),
                      g[m].std().fillna(0).add_suffix('_std')], axis=1).loc[order]
    fa = summ.loc['FedAvg', 'comm_MB_mean']
    summ['comm_reduction_vs_FedAvg'] = np.where(summ.index.str.startswith('Fed'), fa / summ['comm_MB_mean'], np.nan)
    summ.round(4).to_csv(f'{out}/summary.csv')

    def pm(r, k, d=2):
        return f"{r[k + '_mean']:.{d}f} ± {r[k + '_std']:.{d}f}"

    lines = ['| Method | DL MAE (Mb/2min) | UL MAE (Mb/2min) | DL NRMSE | UL NRMSE | Uplink comm (MB) | Reduction vs FedAvg |',
             '|---|---|---|---|---|---|---|']
    for k, r in summ.iterrows():
        red = '-' if np.isnan(r['comm_reduction_vs_FedAvg']) else f"{r['comm_reduction_vs_FedAvg']:.0f}x"
        if k == 'Persistence':
            comm = '0'
        elif k == 'Centralized':
            comm = f"{r['comm_MB_mean']:.2f} (raw data)"
        else:
            comm = f"{r['comm_MB_mean']:.2f}"
        lines.append(f"| {k} | {pm(r, 'down_MAE_Mb')} | {pm(r, 'up_MAE_Mb')} | {pm(r, 'down_NRMSE', 3)} | "
                     f"{pm(r, 'up_NRMSE', 3)} | {comm} | {red} |")

    pc = df.groupby(['method', 'client'])[['down_MAE_Mb', 'up_MAE_Mb']].mean().unstack('client').loc[order]
    pc_lines = ['| Method | ' + ' | '.join(f'{c} DL' for c in CLIENTS) + ' | ' +
                ' | '.join(f'{c} UL' for c in CLIENTS) + ' |', '|---|' + '---|' * 6]
    for k, r in pc.iterrows():
        pc_lines.append(f'| {k} | ' + ' | '.join(f"{r[('down_MAE_Mb', c)]:.1f}" for c in CLIENTS) + ' | ' +
                        ' | '.join(f"{r[('up_MAE_Mb', c)]:.2f}" for c in CLIENTS) + ' |')

    text = ('## Mean over the 3 base stations (mean ± std over seeds)\n\n' + '\n'.join(lines) +
            '\n\n## MAE per base station (Mb per 2 min, mean over seeds)\n\n' + '\n'.join(pc_lines) + '\n')
    open(f'{out}/results_tables.md', 'w', encoding='utf-8').write(text)
    print('\n' + text)
    return summ, pc


# generating plots
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def make_plots(summ, pc, curves, order, clients, example, out):
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID})
    col = dict(zip(order[1:], COLORS))
    col['Persistence'] = '#8a8a8a'
    # fine-tuned versions use the same color as the base method
    for base in ['FedAvg', 'FedProx', 'FedAvg + 8-bit', 'FedAvg + Top-10%']:
        col[base + ' + FT'] = col[base]
    glob_m = [k for k in order if k.startswith('Fed') and not k.endswith('FT')]
    ft_m = [k for k in order if k.endswith('FT')]

    # plot 1: error vs amount of data sent
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for k in glob_m + ft_m:
        r = summ.loc[k]
        ft = k.endswith('FT')
        ax.errorbar(r['comm_MB_mean'] * (1.06 if ft else 1), r['down_MAE_Mb_mean'], yerr=r['down_MAE_Mb_std'],
                    fmt='D' if ft else 'o', ms=8, color=col[k], ecolor=col[k], elinewidth=1.2,
                    capsize=3, mec='white', mew=1.5)
    for k in glob_m:
        r = summ.loc[k]
        ax.annotate(k.replace('FedAvg + ', ''), (r['comm_MB_mean'], r['down_MAE_Mb_mean']),
                    xytext=(8, 2), textcoords='offset points', fontsize=8.5, color=INK)
    for k, ls in [('Local-only', '--'), ('Centralized', ':')]:
        y = summ.loc[k, 'down_MAE_Mb_mean']
        ax.axhline(y, color=INK2, lw=1.2, ls=ls)
        ax.annotate(k, (0, y), xycoords=('axes fraction', 'data'), xytext=(4, -11 if k == 'Local-only' else 3),
                    textcoords='offset points', fontsize=8, color=INK2)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=INK2, ms=7, label='Global federated model'),
                       Line2D([], [], marker='D', ls='', color=INK2, ms=7, label='+ local fine-tuning')],
              fontsize=8.5, frameon=False, loc='upper right')
    ax.set_xscale('log')
    ax.set_xlabel('Total uplink sent to server during training (MB, log scale)')
    ax.set_ylabel('Downlink MAE (Mb per 2 min)')
    ax.set_title('Accuracy vs communication cost', loc='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{out}/fig1_accuracy_vs_comm.png', dpi=160)
    plt.close(fig)

    # plot 2: validation loss vs cumulative uplink
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k in glob_m:
        c = curves[k]
        v = np.mean([[p['val_mse'] for p in s] for s in c], 0)
        x = [p['uplink_MB'] for p in c[0]]
        ax.plot(x, v, color=col[k], lw=2, label=k)
    ax.set_xscale('log')
    ax.set_ylim(top=0.6)
    ax.set_xlabel('Cumulative uplink (MB, log scale)')
    ax.set_ylabel('Validation MSE (scaled)')
    ax.set_title('Convergence vs data sent (mean of seeds)', loc='left', color=INK, fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(f'{out}/fig2_convergence_vs_bytes.png', dpi=160)
    plt.close(fig)

    # plot 3: error per base station
    show = ['Persistence', 'Local-only', 'Centralized', 'FedAvg', 'FedAvg + 8-bit', 'FedAvg + 8-bit + FT']
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    w, xs = 0.13, np.arange(len(CLIENTS))
    for i, k in enumerate(show):
        vals = [pc.loc[k, ('down_MAE_Mb', c)] for c in CLIENTS]
        ax.bar(xs + (i - 2.5) * w, vals, w * 0.88, color=col[k], label=k,
               hatch='////' if k.endswith('FT') else None, edgecolor='white', lw=0)
    ax.set_ylim(0, pc['down_MAE_Mb'].values.max() * 1.3)
    ax.set_xticks(xs, CLIENTS)
    ax.set_ylabel('Downlink MAE (Mb per 2 min)')
    ax.grid(axis='x', visible=False)
    ax.set_title('Downlink error per base station', loc='left', color=INK, fontsize=11)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc='upper left')
    fig.tight_layout()
    fig.savefig(f'{out}/fig3_per_bs_mae.png', dpi=160)
    plt.close(fig)

    # plot 4: real vs predicted traffic, global vs personalized model
    if example is None:
        return
    fig, axes = plt.subplots(len(clients), 1, figsize=(8, 7.2))
    for ax, c in zip(axes, clients):
        with torch.no_grad():
            p = c.inverse(example['global'](c.test[0]).numpy())[:, 0] / 1e6
            pp = c.inverse(example['models'][c.name](c.test[0]).numpy())[:, 0] / 1e6
        y = c.test[2][:, 0] / 1e6
        n = min(360, len(y))   # first 12 hours
        t = np.arange(n) * 2 / 60
        ax.plot(t, y[:n], color='#8a8a8a', lw=1.2, label='Measured')
        ax.plot(t, p[:n], color='#f47230', lw=1.2, label='Global FedAvg + 8-bit')
        ax.plot(t, pp[:n], color='#257de0', lw=1.4, label='Personalized (+ FT)')
        ax.set_title(c.name, loc='left', fontsize=10, color=INK)
        ax.set_ylabel('DL Mb / 2 min')
    axes[0].legend(fontsize=8, frameon=False, loc='upper right')
    axes[-1].set_xlabel('Hours into test period')
    fig.suptitle('Downlink forecasts on test data (first 12 h)', x=0.02, ha='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{out}/fig4_forecasts.png', dpi=160)
    plt.close(fig)



# more plots: bars, radar, box plots, heatmap
def make_extra_plots(df, summ, order, clients, example, out):
    col = dict(zip(order[1:], COLORS))
    col['Persistence'] = '#8a8a8a'
    for base in ['FedAvg', 'FedProx', 'FedAvg + 8-bit', 'FedAvg + Top-10%']:
        col[base + ' + FT'] = col[base]
    trained = [k for k in order if k != 'Persistence']
    per_seed = df.groupby(['method', 'seed'])[['down_MAE_Mb', 'up_MAE_Mb']].mean().reset_index()

    # plot 5: spread over seeds (box plots)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, (key, label) in zip(axes, [('down_MAE_Mb', 'Downlink MAE (Mb per 2 min)'),
                                       ('up_MAE_Mb', 'Uplink MAE (Mb per 2 min)')]):
        data = [per_seed[per_seed.method == k][key].values for k in trained]
        bp = ax.boxplot(data, orientation='horizontal', patch_artist=True, widths=0.6,
                        medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2),
                        capprops=dict(color=INK2), flierprops=dict(marker=''))
        for patch, k in zip(bp['boxes'], trained):
            patch.set_facecolor(col[k])
            patch.set_alpha(0.55)
            patch.set_edgecolor(col[k])
            if k.endswith('FT'):
                patch.set_hatch('////')
        # show every seed as a dot on top of the box
        rng = np.random.default_rng(0)
        for i, d in enumerate(data):
            ax.scatter(d, i + 1 + rng.uniform(-0.15, 0.15, len(d)), s=14, color=INK, zorder=3)
        ax.axvline(summ.loc['Persistence', key + '_mean'], color=INK2, ls='--', lw=1)
        ax.text(summ.loc['Persistence', key + '_mean'], 0.35, ' persistence', fontsize=8, color=INK2, va='bottom')
        ax.set_xlabel(label)
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(1, len(trained) + 1), trained)
    axes[0].invert_yaxis()
    fig.suptitle('Stability across random seeds (each dot is one seed)', x=0.02, ha='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{out}/fig5_box_seeds.png', dpi=160)
    plt.close(fig)

    # plot 6: improvement over persistence (bars)
    p_dl = summ.loc['Persistence', 'down_MAE_Mb_mean']
    p_ul = summ.loc['Persistence', 'up_MAE_Mb_mean']
    imp = pd.DataFrame({'DL': 100 * (p_dl - summ.loc[trained, 'down_MAE_Mb_mean']) / p_dl,
                        'UL': 100 * (p_ul - summ.loc[trained, 'up_MAE_Mb_mean']) / p_ul})
    imp = imp.sort_values('DL')
    fig, ax = plt.subplots(figsize=(8, 5.2))
    y = np.arange(len(imp))
    ax.barh(y + 0.2, imp['DL'], 0.38, color='#257de0', label='Downlink')
    ax.barh(y - 0.2, imp['UL'], 0.38, color='#f47230', label='Uplink')
    for i, (d, u) in enumerate(zip(imp['DL'], imp['UL'])):
        ax.text(d + (0.5 if d >= 0 else -0.5), i + 0.2, f'{d:.1f}%', va='center', fontsize=7.5,
                ha='left' if d >= 0 else 'right', color=INK)
        ax.text(u + (0.5 if u >= 0 else -0.5), i - 0.2, f'{u:.1f}%', va='center', fontsize=7.5,
                ha='left' if u >= 0 else 'right', color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(imp.min().min() - 5, imp.max().max() + 4)
    ax.set_yticks(y, imp.index)
    ax.set_xlabel('MAE reduction vs persistence (%), higher is better')
    ax.grid(axis='y', visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc='lower right')
    ax.set_title('Gain over the naive persistence forecast', loc='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{out}/fig6_bar_improvement.png', dpi=160)
    plt.close(fig)

    # plot 7: data sent to the server (bars)
    comm = summ.loc[[k for k in trained if k != 'Local-only'], 'comm_MB_mean'].sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(range(len(comm)), comm.values, color=[col[k] for k in comm.index], height=0.65)
    for i, v in enumerate(comm.values):
        ax.text(v * 1.08, i, f'{v:.2f} MB', va='center', fontsize=8, color=INK)
    ax.set_xscale('log')
    ax.set_yticks(range(len(comm)), comm.index)
    ax.set_xlim(right=comm.max() * 4)
    ax.set_xlabel('Total uplink during training (MB, log scale)')
    ax.grid(axis='y', visible=False)
    ax.set_title('Communication cost (Centralized = sending raw data once)', loc='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{out}/fig7_bar_communication.png', dpi=160)
    plt.close(fig)

    # plot 8: change vs local training for each base station (heatmap)
    pc = df[df.method.isin(trained)].groupby(['method', 'client'])[['down_MAE_Mb', 'up_MAE_Mb']].mean()
    rel = []
    for k in trained:
        row = []
        for key in ['down_MAE_Mb', 'up_MAE_Mb']:
            for c in CLIENTS:
                row.append(100 * (pc.loc[(k, c), key] / pc.loc[('Local-only', c), key] - 1))
        rel.append(row)
    rel = np.array(rel)
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list('div', ['#257de0', '#efefef', '#ec4647'])
    lim = 20   # colors capped at +-20%, the text shows the real value
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    im = ax.imshow(np.clip(rel, -lim, lim), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            ax.text(j, i, f'{rel[i, j]:+.0f}%', ha='center', va='center', fontsize=8, color=INK)
    ax.set_xticks(range(6), [f'{c}\n{t}' for t in ['DL', 'UL'] for c in CLIENTS], fontsize=8.5)
    ax.set_yticks(range(len(trained)), trained)
    ax.axvline(2.5, color='white', lw=3)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label('MAE change vs Local-only (%)\nblue = better, red = worse')
    ax.set_title('Who gains and who loses from collaboration', loc='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{out}/fig8_heatmap_vs_local.png', dpi=160)
    plt.close(fig)

    # plot 9: radar chart, scores from 0 (worst) to 1 (best) among the shown methods
    radar_m = ['Local-only', 'Centralized', 'FedAvg', 'FedProx + FT', 'FedAvg + 8-bit + FT', 'FedAvg + Top-10% + FT']
    std = per_seed.groupby('method')[['down_MAE_Mb', 'up_MAE_Mb']].std()
    worst_gap = (pc['down_MAE_Mb'].unstack('client').div(pc.loc['Local-only', 'down_MAE_Mb'], axis=1)).max(axis=1)
    raw = pd.DataFrame({
        'DL accuracy': -summ.loc[radar_m, 'down_MAE_Mb_mean'],
        'UL accuracy': -summ.loc[radar_m, 'up_MAE_Mb_mean'],
        'Low comm.': -np.log10(summ.loc[radar_m, 'comm_MB_mean'] + 0.1),
        'Stability\n(seeds)': -std.loc[radar_m].mean(axis=1),
        'Fairness\n(worst BS)': -worst_gap.loc[radar_m],
    })
    score = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
    score = 0.1 + 0.9 * score
    # raw data stays at the base station: yes or no
    score['Data stays\nlocal'] = [0.1 if k == 'Centralized' else 1.0 for k in radar_m]
    labels = list(score.columns)
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    ang += ang[:1]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), subplot_kw=dict(polar=True))
    for ax, k in zip(axes.flat, radar_m):
        v = score.loc[k].tolist()
        v += v[:1]
        c = col[k]
        ax.plot(ang, v, color=c, lw=2)
        ax.fill(ang, v, color=c, alpha=0.25)
        ax.set_xticks(ang[:-1], labels, fontsize=7.5, color=INK)
        ax.tick_params(axis='x', pad=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0], [])
        ax.set_title(k, color=INK, fontsize=10, pad=14)
        ax.grid(color=GRID)
    fig.suptitle('Trade-off profile of each approach (outer = better, scaled among these six)',
                 x=0.02, ha='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{out}/fig9_radar_tradeoffs.png', dpi=160)
    plt.close(fig)

    # plot 10: error of every test sample, global vs personalized model (box plots)
    if example is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, j, name in zip(axes, [0, 1], ['Downlink', 'Uplink']):
        data, pos, colors = [], [], []
        for i, c in enumerate(clients):
            with torch.no_grad():
                pg = c.inverse(example['global'](c.test[0]).numpy())[:, j]
                pp = c.inverse(example['models'][c.name](c.test[0]).numpy())[:, j]
            y = c.test[2][:, j]
            data += [np.abs(pg - y) / 1e6, np.abs(pp - y) / 1e6]
            pos += [i * 3 + 1, i * 3 + 2]
            colors += ['#f47230', '#257de0']
        bp = ax.boxplot(data, positions=pos, widths=0.75, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        for patch, cc in zip(bp['boxes'], colors):
            patch.set_facecolor(cc)
            patch.set_alpha(0.6)
            patch.set_edgecolor(cc)
        ax.set_xticks([1.5, 4.5, 7.5], CLIENTS)
        ax.set_ylabel(f'{name} absolute error (Mb per 2 min)')
        ax.grid(axis='x', visible=False)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color='#f47230', alpha=0.6, label='Global FedAvg + 8-bit'),
                            plt.Rectangle((0, 0), 1, 1, color='#257de0', alpha=0.6, label='Personalized (+ FT)')],
                   frameon=False, fontsize=8.5, loc='upper left')
    fig.suptitle('Per-sample test error, global vs personalized model (outliers hidden)',
                 x=0.02, ha='left', color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{out}/fig10_box_errors.png', dpi=160)
    plt.close(fig)


# main
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--rounds', type=int, default=60)
    ap.add_argument('--quick', action='store_true', help='1 seed and 5 rounds, just to test')
    ap.add_argument('--plots-only', default=None, help='redo plots for an existing results folder')
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.rounds = [0], 5

    here = os.path.dirname(os.path.abspath(__file__))

    # only plotting, no full training
    if args.plots_only:
        out = args.plots_only
        data_dir = os.path.join(here, 'data')
        fetch_data(data_dir)
        clients = [Client(n, data_dir) for n in CLIENTS]
        df = pd.read_csv(f'{out}/per_client_results.csv')
        curves = json.load(open(f'{out}/curves.json'))
        info = json.load(open(f'{out}/run_info.json'))
        order = ['Persistence'] + [m for m in df.method.unique() if m != 'Persistence']
        # retrain the one model used in the forecast plots (same seed, same result)
        print('retraining example model for the forecast plots')
        _, _, example = run_fed(clients, info['seeds'][0], info['rounds'], comp='quant', bits=8, finetune=True)
        summ, pc = make_tables(df, order, out)
        make_plots(summ, pc, curves, order, clients, example, out)
        make_extra_plots(df, summ, order, clients, example, out)
        print('plots saved in', out)
        sys.exit()

    data_dir = os.path.join(here, 'data')
    out = os.path.join(here, 'results_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)

    fetch_data(data_dir)
    clients = [Client(n, data_dir) for n in CLIENTS]
    for c in clients:
        print(f'{c.name:9s} train={c.n} val={len(c.val[0])} test={len(c.test[0])}')
    n_params = sum(p.numel() for p in LSTMForecaster().parameters())
    print('model parameters:', n_params)

    R = args.rounds
    methods = {
        'Local-only':               lambda s: run_local(clients, s, R),
        'Centralized':              lambda s: run_central(clients, s, R),
        'FedAvg':                   lambda s: run_fed(clients, s, R),
        'FedProx':                  lambda s: run_fed(clients, s, R, prox_mu=0.01),
        'FedAvg + 8-bit':           lambda s: run_fed(clients, s, R, comp='quant', bits=8),
        'FedAvg + 4-bit':           lambda s: run_fed(clients, s, R, comp='quant', bits=4),
        'FedAvg + Top-10%':         lambda s: run_fed(clients, s, R, comp='topk', k_frac=0.10),
        'FedAvg + Top-1%':          lambda s: run_fed(clients, s, R, comp='topk', k_frac=0.01),
        'FedAvg + FT':              lambda s: run_fed(clients, s, R, finetune=True),
        'FedProx + FT':             lambda s: run_fed(clients, s, R, prox_mu=0.01, finetune=True),
        'FedAvg + 8-bit + FT':      lambda s: run_fed(clients, s, R, comp='quant', bits=8, finetune=True),
        'FedAvg + Top-10% + FT':    lambda s: run_fed(clients, s, R, comp='topk', k_frac=0.10, finetune=True),
    }
    order = ['Persistence'] + list(methods)

    # running all experiments
    rows, curves, example = [], {}, None
    for c in clients:
        rows.append({'method': 'Persistence', 'seed': -1, 'client': c.name, 'comm_MB': 0, **persistence(c)})
    t_start = time.time()
    for name, fn in methods.items():
        for s in args.seeds:
            t0 = time.time()
            res, bits, extra = fn(s)
            if extra is not None:
                curves.setdefault(name, []).append(extra['curve'])
                if name == 'FedAvg + 8-bit + FT' and s == args.seeds[0]:
                    example = extra   # keep this one for the forecast plot
            for cn, m in res.items():
                rows.append({'method': name, 'seed': s, 'client': cn, 'comm_MB': bits / 8e6,
                             **{k: v for k, v in m.items() if k != 'scaled_mse'}})
            dl = np.mean([m['down_MAE_Mb'] for m in res.values()])
            ul = np.mean([m['up_MAE_Mb'] for m in res.values()])
            print(f'{name:22s} seed={s}  {time.time() - t0:5.1f}s  DL MAE={dl:6.2f}  UL MAE={ul:5.2f}  '
                  f'uplink={bits / 8e6:6.2f} MB', flush=True)

    # saving results
    df = pd.DataFrame(rows)
    df.to_csv(f'{out}/per_client_results.csv', index=False)
    json.dump(curves, open(f'{out}/curves.json', 'w'))
    json.dump({'seeds': args.seeds, 'rounds': R, 'n_params': n_params,
               'runtime_min': round((time.time() - t_start) / 60, 1)}, open(f'{out}/run_info.json', 'w'))
    summ, pc = make_tables(df, order, out)
    make_plots(summ, pc, curves, order, clients, example, out)
    make_extra_plots(df, summ, order, clients, example, out)
    print('all results saved in', out)
