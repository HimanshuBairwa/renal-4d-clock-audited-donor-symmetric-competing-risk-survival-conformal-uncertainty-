"""Render a print-only renal figure; never save to a certified artifact path."""
import argparse
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '05_Implementation'))
from experiment_io import persist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('save', 'check'))
    mode = parser.parse_args().mode
    import matplotlib as mpl
    mpl.use('Agg')
    from figures_v4 import draw
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    name = 'renal_esrd_v4'
    base = '07_Results/Figures/Unified_' + name
    r = json.loads((ROOT / f'06_Experiments/Unified/results/{name}.json').read_bytes())['results']
    # JSON sorts keys; restore the panel's display order, not any numerical value.
    lab = r['creatinine']['730']
    order = ('Fixed', 'v3_local', 'diffusion', 'asymmetric', 'CQR')
    if set(order) != set(lab['methods']):
        raise ValueError('unexpected renal interval arms')
    lab['methods'] = {k: lab['methods'][k] for k in order}
    mpl.rcParams.update({'svg.hashsalt':'btp-unified-v1', 'font.family':'DejaVu Sans',
                         'svg.fonttype':'none', 'figure.dpi':120, 'savefig.dpi':120})
    fig = draw(name, r)
    fig.tight_layout()

    def files(stem):
        result = {}
        for ext, meta in [('svg', {'Date':None, 'Creator':'BTP reproducible benchmark'}),
                          ('png', {'Software':'BTP reproducible benchmark'})]:
            with io.BytesIO() as data:
                fig.savefig(data, format=ext, metadata=meta, facecolor='white')
                result[stem + '.' + ext] = data.getvalue()
        return result

    try:
        # Refuse publication unless the aggregate reproduces the original render first.
        persist(files(base), 'check')
        ax = fig.axes[1]
        ticks = ax.get_xticks()
        labels = ax.xaxis.get_major_formatter().format_ticks(ticks)
        zero = list(ticks).index(0.)
        keep = {x: ('0' if i == zero else labels[i]) for i, x in enumerate(ticks)
                if i == zero - 1 or (i - zero) % 2 == 0}
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: keep.get(x, '')))
        # No second layout pass: preserve panel sizes, limits, tick locations and marks.
        print(json.dumps(persist(files(base + '_print'), mode), sort_keys=True))
    finally:
        plt.close(fig)


if __name__ == '__main__':
    main()
