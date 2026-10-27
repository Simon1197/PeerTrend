"""Parse the additional_metrics LaTeX table and generate the per-sector
'highest-BA method' paragraphs used in summary_of_additional_metrics."""
import re
import sys

SECTORS = [('Communication Services', ['ATVI', 'GOOG', 'NFLX']),
           ('Consumer Discretionary', ['AMZN', 'EBAY', 'SBUX']),
           ('Information Technology', ['ADBE', 'IBM', 'NVDA']),
           ('Real Estate', ['AMT', 'PLD', 'VICI']),
           ('Financials', ['JPM', 'NDAQ', 'SCHW']),
           ('Health Care', ['JNJ', 'CVS', 'BIO'])]
EXCLUDE = {'Persistence'}  # reference rule, not one of the paper's baselines


def parse(path):
    data, stock = {}, None
    for line in open(path, encoding='utf-8'):
        m = re.search(r'textbf\{([A-Z]+)\}\}\}\}', line)
        if m:
            stock = m.group(1)
        m = re.match(r'\s*&\s*([A-Za-z0-9\- ()]+?)\s*&\s*([-\d.].*)\\\\', line)
        if m and stock and m.group(1) not in EXCLUDE:
            vals = [v.replace(chr(92), '').strip() for v in m.group(2).split('&')]
            data.setdefault(stock, {})[m.group(1)] = [v for v in vals if v]
    return data


def leaders(rows, off):
    best = max(float(v[off]) for v in rows.values())
    return [(name, v[off:off + 5]) for name, v in rows.items() if float(v[off]) == best]


def fmt(items):
    parts = [f'{n} (BA {v[0]}, MCC {v[1]}, ROC-AUC {v[2]}, Brier {v[3]}, DA {v[4]})' for n, v in items]
    return parts[0] if len(parts) == 1 else ', '.join(parts[:-1]) + ' and ' + parts[-1]


def paragraphs(data):
    out = []
    for sector, tickers in SECTORS:
        sents = [f'{tk} has its highest-BA uptrend result with {fmt(leaders(data[tk], 0))}, '
                 f'and its highest-BA downtrend result with {fmt(leaders(data[tk], 5))}.'
                 for tk in tickers]
        out.append('\\textbf{' + sector + ':} ' + ' '.join(sents))
    return out


if __name__ == '__main__':
    print('\n\n'.join(paragraphs(parse(sys.argv[1]))))
