"""TAMID Quant strategy script interface, version 1.

A strategy script is one Python module with three top-level names:

  DATA    a list literal of data requests (see DATA_FIELDS). Slice 2 pulls exactly these datasets.
  PARAMS  a dict literal of tunable numbers, strings and booleans. The backtester may override them.
  positions(data, params) -> pandas.DataFrame of target weights.

Contract for positions():
  * data maps each DATA "name" to a pandas DataFrame indexed by a UTC DatetimeIndex (ascending), with
    MultiIndex columns (symbol, field). data["prices"].xs("close", axis=1, level="field") gives a
    symbol-by-time frame.
  * Return target portfolio weights: index = timestamps from the data, columns = tradable symbols
    (symbols of DATA entries with "tradable": True), values = signed fraction of equity
    (1.0 = 100% long, -0.5 = 50% short; for a Kalshi contract, + is YES and - is NO).
  * The row at time t may use only data stamped at or before t. The backtester fills at t+1, so a
    script never needs to shift its own output.
  * Missing rows mean "hold the previous target"; NaN means flat.
  * No file, network, process or environment access. Allowed imports are in ALLOWED_IMPORTS.

This module validates scripts statically. Nothing here executes member code.
"""
import ast
import re

VERSION = 1
SOURCES = {
    'yahoo': 'Daily bars for equities, ETFs, indices, FX and futures (Yahoo Finance)',
    'kalshi': 'Kalshi market or series prices and settlements (public API)',
    'polymarket': 'Polymarket market prices',
    'fred': 'FRED macro and rates series',
    'coinbase': 'Crypto spot candles (Coinbase)',
    'options': 'Option chains (IV, greeks, bid/ask) for listed equities',
    'calendar': 'Event calendars (earnings, FOMC, sports schedules) as dated rows',
    'upload': 'A dataset a member uploaded to the lab (symbols = upload ids)',
}
FREQUENCIES = ['1m', '5m', '1h', '1d', '1w', '1mo', 'event']
DATA_FIELDS = {
    'name': 'Identifier the script uses: data[name]',
    'source': 'One of SOURCES',
    'symbols': 'Tickers, series ids or market tickers',
    'fields': 'Columns per symbol, e.g. open, high, low, close, volume, adj_close, yes_bid, yes_ask, value',
    'frequency': 'One of FREQUENCIES',
    'start': 'ISO date of the first row needed, including warm-up history',
    'end': 'ISO date or null for "to today"',
    'tradable': 'True when positions() may return weights for these symbols',
    'description': 'One line: what this data is for',
}
ALLOWED_IMPORTS = {'numpy', 'pandas', 'math', 'statistics', 'scipy', 'sklearn', 'statsmodels', 'datetime',
                   'typing', 'collections', 'itertools', 'functools', 'dataclasses', 'enum', '__future__'}
BLOCKED_CALLS = {'open', 'exec', 'eval', 'compile', '__import__', 'globals', 'locals', 'vars', 'input',
                 'breakpoint', 'help', 'exit', 'quit', 'memoryview', 'setattr', 'delattr'}
NAME_RE = re.compile(r'^[a-z][a-z0-9_]{0,39}$')

TEMPLATE = '''"""Strategy script, TAMID Quant interface v1."""
import numpy as np
import pandas as pd

DATA = [
    {
        "name": "prices",
        "source": "yahoo",
        "symbols": ["SPY"],
        "fields": ["close"],
        "frequency": "1d",
        "start": "2015-01-01",
        "end": None,
        "tradable": True,
        "description": "Daily closes for the traded instrument",
    },
]

PARAMS = {
    "lookback": 200,
}


def positions(data: dict[str, pd.DataFrame], params: dict) -> pd.DataFrame:
    close = data["prices"].xs("close", axis=1, level="field")
    trend = close > close.rolling(params["lookback"]).mean()
    return trend.astype(float)
'''

SPEC = {
    'version': VERSION,
    'entrypoint': 'positions(data, params) -> pandas.DataFrame',
    'contract': __doc__.split('Contract for positions():', 1)[1].split('This module', 1)[0].strip(),
    'data_fields': DATA_FIELDS,
    'sources': SOURCES,
    'frequencies': FREQUENCIES,
    'allowed_imports': sorted(ALLOWED_IMPORTS - {'__future__'}),
    'template': TEMPLATE,
}


def _check(cid, ok, detail=''):
    return {'id': cid, 'ok': bool(ok), 'detail': detail}


def validate_data(spec):
    """Return a list of problems with a DATA list (empty when valid)."""
    problems = []
    if not isinstance(spec, list) or not spec:
        return ['DATA must be a non-empty list']
    names = set()
    tradable = 0
    for i, item in enumerate(spec):
        where = f'DATA[{i}]'
        if not isinstance(item, dict):
            problems.append(f'{where} must be a dict')
            continue
        name = item.get('name')
        if not isinstance(name, str) or not NAME_RE.match(name):
            problems.append(f'{where}.name must be a lowercase identifier')
        elif name in names:
            problems.append(f'{where}.name "{name}" is repeated')
        else:
            names.add(name)
        if item.get('source') not in SOURCES:
            problems.append(f'{where}.source must be one of {", ".join(SOURCES)}')
        symbols = item.get('symbols')
        if not isinstance(symbols, list) or not symbols or not all(isinstance(s, str) and s for s in symbols):
            problems.append(f'{where}.symbols must be a non-empty list of strings')
        fields = item.get('fields')
        if not isinstance(fields, list) or not fields or not all(isinstance(f, str) and f for f in fields):
            problems.append(f'{where}.fields must be a non-empty list of strings')
        if item.get('frequency') not in FREQUENCIES:
            problems.append(f'{where}.frequency must be one of {", ".join(FREQUENCIES)}')
        for key in ('start', 'end'):
            value = item.get(key)
            if value is not None and not (isinstance(value, str) and re.match(r'^\d{4}-\d{2}-\d{2}$', value)):
                problems.append(f'{where}.{key} must be YYYY-MM-DD or None')
        if item.get('start') is None:
            problems.append(f'{where}.start is required')
        tradable += bool(item.get('tradable'))
        unknown = set(item) - set(DATA_FIELDS)
        if unknown:
            problems.append(f'{where} has unknown keys: {", ".join(sorted(unknown))}')
    if not tradable:
        problems.append('At least one DATA entry must be tradable')
    return problems


def validate_params(params):
    if not isinstance(params, dict):
        return ['PARAMS must be a dict']
    problems = []
    for key, value in params.items():
        if not isinstance(key, str) or not NAME_RE.match(key):
            problems.append(f'PARAMS key {key!r} must be a lowercase identifier')
        if not isinstance(value, (int, float, str, bool, list)) or isinstance(value, list) and not all(
                isinstance(v, (int, float, str, bool)) for v in value):
            problems.append(f'PARAMS["{key}"] must be a number, string, boolean or flat list')
    return problems


def literal(tree, name):
    """Return (found, value, error) for a top-level NAME = <literal> assignment."""
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets) and node.value is not None:
            try:
                return True, ast.literal_eval(node.value), ''
            except (ValueError, SyntaxError, TypeError):
                return True, None, f'{name} must be a plain literal (no expressions)'
    return False, None, f'{name} is not defined at top level'


def check(script):
    """Static checks for a script. Returns (checks, data_spec, params); spec/params are None when unreadable."""
    checks = []
    try:
        tree = ast.parse(script)
    except SyntaxError as e:
        return [_check('syntax', False, f'line {e.lineno}: {e.msg}')], None, None
    checks.append(_check('syntax', True))

    bad_imports = []
    bad_calls = []
    dunders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad_imports += [a.name for a in node.names if a.name.split('.')[0] not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or '').split('.')[0] not in ALLOWED_IMPORTS or node.level:
                bad_imports.append(node.module or '.')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            bad_calls.append(node.func.id)
        elif isinstance(node, ast.Attribute) and node.attr.startswith('__') and node.attr.endswith('__'):
            dunders.append(node.attr)
    checks.append(_check('imports', not bad_imports, ', '.join(sorted(set(bad_imports)))))
    checks.append(_check('sandbox', not bad_calls and not dunders, ', '.join(sorted(set(bad_calls + dunders)))))

    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'positions'), None)
    if fn is None:
        checks.append(_check('entrypoint', False, 'def positions(data, params) is missing'))
    else:
        args = fn.args
        ok = len(args.posonlyargs + args.args) == 2 and not args.vararg and not args.kwonlyargs
        checks.append(_check('entrypoint', ok, '' if ok else 'positions must take exactly (data, params)'))

    found, spec, err = literal(tree, 'DATA')
    problems = [err] if err else validate_data(spec)
    checks.append(_check('data', not problems, '; '.join(problems[:6])))

    found_p, params, err_p = literal(tree, 'PARAMS')
    problems_p = [err_p] if err_p else validate_params(params)
    checks.append(_check('params', not problems_p, '; '.join(problems_p[:6])))

    if isinstance(spec, list) and fn is not None:
        used = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        declared = {d.get('name') for d in spec if isinstance(d, dict)}
        unused = sorted(n for n in declared if n and n not in used)
        checks.append(_check('data_used', not unused, ', '.join(unused)))
    return checks, (spec if isinstance(spec, list) else None), (params if isinstance(params, dict) else None)


def passed(checks):
    return all(c['ok'] for c in checks)


def replace_literal(script, name, value):
    """Rewrite the top-level NAME = <literal> assignment with a new value (pretty-printed)."""
    import json
    tree = ast.parse(script)
    rendered = json.dumps(value, indent=4).replace(': null', ': None').replace(': true', ': True').replace(': false', ': False')
    rendered = re.sub(r'(?<=[\[,\s])null(?=[,\]\s])', 'None', rendered)
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            lines = script.splitlines(keepends=True)
            start, end = node.lineno - 1, node.end_lineno
            return ''.join(lines[:start]) + f'{name} = {rendered}\n' + ''.join(lines[end:])
    return script.rstrip('\n') + f'\n\n{name} = {rendered}\n'
