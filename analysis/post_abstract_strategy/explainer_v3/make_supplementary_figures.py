"""Plot archived MADI results for the v3 explainer. No new model fits."""

import ast
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
ROOT = PROJECT.parent.parent
WORK = PROJECT / 'work'
BLUE, ORANGE, TEAL, GREY = '#2168a9', '#bb591f', '#137b70', '#566774'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.labelcolor': '#192c3b', 'text.color': '#192c3b',
    'axes.titlelocation': 'left', 'axes.titleweight': 'bold', 'axes.axisbelow': True,
    'grid.color': '#dfe7eb', 'grid.linewidth': .7, 'legend.frameon': False,
    'savefig.dpi': 235, 'savefig.facecolor': 'white',
})


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', pad_inches=.15)
    plt.close(fig)


def noise():
    log = (WORK / 'one_subject/run_sub-002.log').read_text(encoding='utf-8')
    def row(label):
        line = next(line for line in log.splitlines() if line.strip().startswith(label))
        return ast.literal_eval(line[line.index('['):])

    labels = [s.replace('D', 'Δ').replace('b', '\n') for s in row("shell             [")]
    thermal = np.array(row('sigma_thermal')) * 100
    discrepancy = np.array(row('discrepancy SD')) * 100
    residual = np.array(row('mean residual')) * 100
    fig, (top, bot) = plt.subplots(2, 1, figsize=(9.5, 4.05), sharex=True,
                                   gridspec_kw={'height_ratios': [1.25, 1]}, layout='constrained')
    x = np.arange(len(labels))
    top.plot(x, thermal, 'o-', color=BLUE, label='Thermal SD from direction splits')
    top.plot(x, discrepancy, 's-', color=ORANGE, label='Recurring discrepancy scale')
    top.axhline(1.0934, color=GREY, ls='--', lw=1, label='Common fit tolerance')
    top.set(ylabel='Scale (% of S₀)', ylim=(0, 1.62), title='A   How large are the errors?')
    top.legend(loc='upper center', ncol=3, fontsize=8)
    bot.bar(x, residual, color=np.where(residual >= 0, TEAL, GREY), width=.52)
    bot.set(ylabel='Mean residual (% of S₀)', title='B   Which way does the fit miss?', ylim=(-.9, 1.15))
    bot.set_xticks(x, labels)
    bot.axhline(0, color=GREY, lw=.8)
    for ax in (top, bot):
        ax.axvline(4.5, color='#a7b6bf', ls=':', lw=1)
        ax.grid(axis='y')
    save(fig, 'v3_01_noise_and_residuals')


def diffusivity():
    base = WORK / 'one_subject'
    profiles = pd.read_csv(base / 'E_alpha_profile_sub-002.csv')
    profiles = profiles[profiles.region.eq('cortical_GM')]
    tiers = pd.read_csv(base / 'D_tiers_arms_sub-002.csv')
    tiers = tiers[tiers.like.eq('sigma_m') & tiers.arm.eq('all 9')]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.65, 3.6), layout='constrained',
                                    gridspec_kw={'width_ratios': [1.3, 1]})
    inputs = [('nine (b>=1500)', 'a=1', 'Nine, amplitude fixed', BLUE),
              ('nine (b>=1500)', 'a free', 'Nine, amplitude free', TEAL),
              ('low/mid b<=3450 (7)', 'a=1', 'Low/mid b, fixed', ORANGE),
              ('high b>=3450 (6)', 'a=1', 'High b, fixed', ORANGE)]
    for y, (subset, mode, desc, color) in enumerate(inputs):
        row = profiles[profiles.subset.eq(subset) & profiles['mode'].eq(mode)].iloc[0]
        left.hlines(y, row.alpha_lo, row.alpha_hi, color=color, lw=3, alpha=.55)
        left.plot(row.alpha_best, y, 'o', color=color)
    left.set_yticks(range(len(inputs)), [i[2] for i in inputs])
    left.invert_yaxis()
    left.axvline(1, color=GREY, ls=':', lw=1)
    left.grid(axis='x')
    left.set(xlabel='Diffusivity multiplier α', xlim=(.35, 1.31),
             title='A   Which α fits the cortical curve?')
    tier_names = ['T0 a=1,alpha=1', 'T1 amp free', 'T2 amp+alpha free']
    m = tiers.groupby('tier')[['rho_cv','V_cv']].median().reindex(tier_names) * 100
    x = np.arange(len(tier_names))
    for shift, key, color, label in [(-.18, 'rho_cv', BLUE, 'Density'), (.18, 'V_cv', ORANGE, 'Volume')]:
        bars = right.bar(x + shift, m[key], .33, color=color, label=label)
        right.bar_label(bars, fmt='%.0f%%', fontsize=8, padding=3)
    right.set_xticks(x, ['T0\nBoth fixed','T1\nFree amplitude','T2\nFree both'])
    right.set(ylabel='Median posterior SD / mean (%)', ylim=(0, 40),
              title='B   How wide are the nine-shell fits?')
    right.legend(loc='upper left', fontsize=8)
    right.grid(axis='y')
    save(fig, 'v3_02_diffusivity_and_amplitude')


def restriction():
    text = (PROJECT / 'probes/outputs/d0_probe2_run.log').read_text(encoding='utf-8')
    found = re.findall(r'node rho=.*?vi=([0-9.]+):.*?\n\s+k: (\[.*?\]).*?\n\s+r: (\[.*?\])', text)
    sweeps = {vi: (ast.literal_eval(k), ast.literal_eval(r)) for vi, k, r in found}
    fig, ax = plt.subplots(figsize=(8.8, 3.45), layout='constrained')
    for (vi, (k, ratios)), color in zip(sweeps.items(), [BLUE, ORANGE]):
        ax.plot(k, ratios, 'o-', ms=3, lw=1.6, color=color, label=f'Fixed library packing {float(vi):.3f}')
    ax.axhline(1, color=GREY, ls='--', lw=1, label='No change with Δ')
    ax.axhspan(.88, .92, color=TEAL, alpha=.25, label='Reported CDMD observed band')
    for rate, ratio, label, pos in [(50.1, 1, '≈50 s⁻¹ to reach 1.0', (50, 1.44)),
                                    (61.9, .90, '≈62 s⁻¹ to reach 0.90', (80, 1.20))]:
        ax.annotate(label, (rate, ratio), xytext=pos, fontsize=9,
                    arrowprops={'arrowstyle': '-', 'color': GREY, 'lw': .8})
    ax.set(xlabel='Assigned MADI outward rate (s⁻¹)', ylabel='Signal ratio S(Δ49) / S(Δ19)',
           title='At fixed geometry and b = 4250, the cell model needs exchange to reverse its rise',
           xlim=(-3, 133), ylim=(.4, 2.12))
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(axis='y')
    save(fig, 'v3_03_restriction_offset')


def analytical():
    results = json.loads((ROOT / 'analysis/outputs/interp_to_equation/probe_results.json').read_text(encoding='utf-8'))['karger']
    stats = results['max_abs_residual_over_sigma_m']
    fig, ax = plt.subplots(figsize=(8.9, 2.4), layout='constrained')
    fields = [('median','Median', BLUE, 'o'), ('p95','95th percentile', ORANGE, 's')]
    for field, label, color, marker in fields:
        vals = [s[field] for s in stats.values()]
        ax.scatter(vals, [1, 0], s=58, color=color, marker=marker, label=label, zorder=3)
        for x, y in zip(vals, [1, 0]):
            ax.annotate(f'{x:.2f}', (x, y), xytext=(7, -3), textcoords='offset points', fontsize=9)
    ax.axvline(1, color=GREY, ls=':', lw=1)
    ax.set_yticks([1, 0], ['Fraction and rate fixed\nto simulation truth', 'All four parameters free'])
    ax.set(xlim=(0, 12.7), ylim=(-.4, 1.53), xlabel='Largest absolute shell error per entry (units of σₘ)',
           title='Ordinary Kärger fitted to 600 simulated MADI entries')
    ax.legend(loc='upper right', ncol=2, fontsize=8)
    ax.grid(axis='x')
    save(fig, 'v3_04_analytical_recovery')


def window():
    table = pd.read_csv(WORK / 'preproc_test_ratios.csv')
    c = table[table.level.eq('class median')].copy()
    c = c[~c.variant.str.contains('own sigma|2nd-moment rawsig|rawsig rule voxels', regex=True)]
    groups = [('sub-02 (rule', 'Sub-02 raw'), ('sub-03 (rule', 'Sub-03 raw'),
              ('sub-01raw (rule', 'Sub-01 raw'), ('sub-01pre (rule', 'Sub-01 preprocessed')]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True, layout='constrained')
    modes = [('a=1', 'Amplitude fixed', BLUE, 'o'), ('a free', 'Amplitude free', ORANGE, 'D')]
    for ax, metric, title, xlim in zip(axs, ['V_ratio','k_ratio'], ['A   Fitted volume', 'B   Fitted outward rate'],
                                      [(.36, 1.18), (.84, 1.61)]):
        ax.axvline(1, color=GREY, ls=':', lw=1, label='Stable parameter')
        ax.axvline(.65 if metric == 'V_ratio' else 1.3, color=TEAL, ls='--', lw=1)
        for y, (key, _) in enumerate(groups):
            for (mode, label, color, marker), offset in zip(modes, [-.13,.13]):
                s = c[c['mode'].eq(mode) & c['set'].str.contains(key, regex=False)]
                assert len(s) == 3, (mode, key, len(s))
                ax.scatter(s[metric], y + offset + np.array([-.025, 0, .025]), color=color, marker=marker,
                           s=27, alpha=.8, label=label if y == 0 else None)
        ax.set(xlim=xlim, ylim=(3.55, -.55), title=title, xlabel='Connectome 2.0 / CDMD ratio')
        ax.grid(axis='x')
    axs[0].set_yticks(range(len(groups)), [g[1] for g in groups])
    axs[1].legend(loc='upper right', bbox_to_anchor=(1, -0.19), ncol=3, fontsize=8)
    save(fig, 'v3_05_window_robustness')


if __name__ == '__main__':
    noise()
    diffusivity()
    restriction()
    analytical()
    window()
