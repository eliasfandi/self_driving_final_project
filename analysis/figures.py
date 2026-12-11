"""Draw the report figures into analysis/figures/."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from data import FAST, MODELS, Run, displacement

OUT = Path(__file__).resolve().parent / 'figures'
BF16, INT8 = '#2a78d6', '#eb6834'
INK, MUTED = '#191919', '#666666'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7.5, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999999',
    'axes.linewidth': 0.6, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.labelcolor': INK, 'text.color': INK,
})

SUCCESS = [
    ('recogdrive', '592f9e4317dd52e2', 'ReCogDrive'),
    ('drivevla', '592f9e4317dd52e2', 'DriveVLA-W0'),
    ('autovla', '592f9e4317dd52e2', 'AutoVLA'),
]
FAILURES = [
    ('autovla', 'c4884a363f805a18', '(a) misses the turn'),
    ('autovla', 'c73914d4fedc513f', '(b) does not stop'),
    ('autovla', '0481cf2b75f1532f', '(c) veers left'),
]


def trajectories(scenes, name, xlim, ylim, ticks, legend):
    # sizes in inches: three equal panels at true scale in one text column
    left, right, bottom, top, gap, width = 0.42, 0.04, 0.36, 0.32, 0.12, 3.4
    panel = (width - left - right - 2 * gap) / 3
    tall = panel * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    height = bottom + tall + top
    fig, axes = plt.subplots(1, len(scenes), figsize=(width, height), sharex=True, sharey=True)
    fig.subplots_adjust(left=left / width, right=1 - right / width, bottom=bottom / height,
                        top=1 - top / height, wspace=gap / panel)
    for ax, (model, token, title) in zip(axes, scenes):
        score = {}
        for kind, color, marker, label in [('fp16', BF16, 'o', 'BF16'),
                                           ('int8', INT8, 's', 'INT8')]:
            run = Run(f'{model}-{kind}')
            i = run.tokens.index(token)
            path = np.vstack([[0, 0], run.poses[i, :, :2]])
            # the ego frame is x forward, y left; plot forward as up
            ax.plot(-path[:, 1], path[:, 0], color=color, marker=marker, lw=1.4,
                    ms=4.6 if kind == 'fp16' else 2.8, label=label)
            score[kind] = run.epdms[i]
        ax.plot(0, 0, marker='^', color=INK, ms=6, ls='none', zorder=4)
        ax.set_title(f'{title}\nscore {score["fp16"]:.0f} → {score["int8"]:.0f}')
        ax.grid(color='#e6e6e6', lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xticks(ticks)
        ax.tick_params(pad=2)
        print(name, title, token, f'{score["fp16"]:.1f} -> {score["int8"]:.1f}')
    axes[0].set_xlim(xlim)
    axes[0].set_ylim(ylim)
    axes[0].set_ylabel('forward (m)')
    axes[1].set_xlabel('lateral (m)', labelpad=2)
    axes[0].legend(frameon=False, loc=legend, handlelength=1.4, borderaxespad=0.1)
    fig.savefig(OUT / f'{name}.pdf')


def two_modes():
    bf16, int8 = Run('autovla-fp16'), Run('autovla-int8')
    moved = displacement(bf16, int8)
    lost = (bf16.epdms > 0) & (int8.epdms == 0)
    fig, ax = plt.subplots(figsize=(3.4, 1.7), layout='constrained')
    ax.scatter(int8.latency[~lost], moved[~lost], s=20, facecolor='white', edgecolor=INT8,
               lw=0.9, label='other scenes')
    ax.scatter(int8.latency[lost], moved[lost], s=22, color=INT8, edgecolor='white', lw=0.5,
               label='EPDMS drops to 0', zorder=3)
    ax.axvline(np.median(bf16.latency), color=BF16, lw=1.2)
    ax.text(np.median(bf16.latency) + 0.05, 9.5, 'BF16\nmedian', color=MUTED, fontsize=7)
    fast = int8.latency < FAST
    ax.text(3.35, 4.2, f'{np.sum(~fast)} slow scenes:\nmostly the same path', fontsize=7.5)
    ax.text(1.04, 14.2, f'{np.sum(fast)} fast\nscenes', fontsize=7.5)
    ax.set_xlim(1.0, 5.5)
    ax.set_ylim(-0.6, 20)
    ax.grid(color='#e6e6e6', lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel('INT8 latency (s)')
    ax.set_ylabel('mean distance to\nBF16 trajectory (m)')
    ax.legend(frameon=False, loc='upper right', borderaxespad=0, handletextpad=0.2)
    fig.savefig(OUT / 'autovla_modes.pdf')


OUT.mkdir(parents=True, exist_ok=True)
trajectories(SUCCESS, 'success', (-5, 13), (-2, 19), [0, 5, 10], 'lower right')
trajectories(FAILURES, 'autovla_failures', (-15, 15), (-3, 46), [-10, 0, 10], 'upper left')
two_modes()
