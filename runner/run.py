"""TAMID Quant backtest runner. Runs ONLY inside an isolated Vercel Sandbox microVM.

The sandbox has no network (deny-all policy), no environment secrets and its own CPU, memory and time
limits. This file is copied in with the member's script, the job and the data, then started as
    python -I run.py /work
It writes /work/result.json and never raises.

Simulation (interface v1):
  * positions(data, params) returns target weights at time t, using data stamped at or before t.
  * A target set at t is filled at the t+1 price (the next bar of the traded series), then held.
    So the weight decided on bar t first earns the move from bar t+1 to bar t+2. Nothing at t+1 is
    known when the target is set.
  * Missing rows hold the previous target; NaN means flat. Gross leverage is capped by job.max_leverage.
  * Weights drift with prices between bars. A symbol trades when its target changes, or when it has
    drifted more than job.rebalance_band (default 0.05) from its target; the fill trades the gap. Every fill pays fee_bps + slippage_bps on the traded notional. Kalshi contracts pay
    Kalshi's taker fee instead of fee_bps: 0.07 x contracts x p x (1 - p), i.e. 0.07 x (1 - p) per
    dollar of YES traded at price p.
"""
import json
import math
import os
import resource
import signal
import sys
import time
import traceback

T0 = time.time()
WORK = sys.argv[1] if len(sys.argv) > 1 else '/work'
RESULT = os.path.join(WORK, 'result.json')
MAX_POINTS = 1500
PRICE_FIELDS = ('adj_close', 'close', 'mid', 'price', 'value', 'yes_price')


OUT = open(RESULT, 'w')  # opened before any member code runs; the guard refuses every later write


def write(result):
    result['runner_ms'] = int((time.time() - T0) * 1000)
    OUT.seek(0)
    OUT.truncate()
    json.dump(result, OUT, default=str, allow_nan=False)
    OUT.flush()


def fail(stage, message, detail=''):
    write({'ok': False, 'stage': stage, 'error': str(message)[:2000], 'detail': str(detail)[-4000:]})
    sys.exit(0)


def limits(job):
    mem = int(job.get('memory_mb', 2048)) * 1024 * 1024
    for res, value in ((resource.RLIMIT_AS, mem * 2), (resource.RLIMIT_CPU, int(job.get('cpu_seconds', 110))),
                       (resource.RLIMIT_FSIZE, 64 * 1024 * 1024), (resource.RLIMIT_NPROC, 512)):
        try:
            resource.setrlimit(res, (value, value))
        except (ValueError, OSError):
            pass

    def on_alarm(signum, frame):
        raise TimeoutError(f"The script ran longer than {job.get('wall_seconds', 100)} seconds")
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(int(job.get('wall_seconds', 100)))


def guard(allowed_roots):
    """Audit hook: after this, the process can read only installed Python code and cannot reach the
    network, start processes or write files. Audit hooks cannot be removed once added."""
    roots = tuple(os.path.realpath(r) + os.sep for r in allowed_roots if r)
    blocked = ('socket.', 'subprocess.', 'os.system', 'os.exec', 'os.posix_spawn', 'os.spawn', 'os.fork',
               'os.kill', 'os.remove', 'os.unlink', 'os.rename', 'os.rmdir', 'os.mkdir', 'os.chmod', 'os.chown',
               'os.putenv', 'os.unsetenv', 'os.truncate', 'os.link', 'os.symlink', 'shutil.', 'urllib.',
               'http.client', 'ftplib.', 'smtplib.', 'pty.', 'webbrowser.', 'sys.settrace',
               'sys.setprofile', 'os.chdir', 'resource.setrlimit')

    def hook(event, args):
        if event == 'open':
            path, mode = args[0], args[1]
            if isinstance(path, int):
                return
            real = os.path.realpath(os.fsdecode(path))
            writing = isinstance(mode, str) and any(c in mode for c in 'wax+')
            if writing or not real.startswith(roots):
                raise PermissionError(f'File access is not allowed in TAMID Quant scripts: {os.fsdecode(path)}')
        elif event.startswith(blocked):
            raise PermissionError(f'{event} is not allowed in TAMID Quant scripts')
    sys.addaudithook(hook)


def load_frame(pd, path):
    df = pd.read_csv(path, header=[0, 1], index_col=0)
    df.index = pd.to_datetime(df.index, utc=True, format='ISO8601')
    df.index.name = 'ts'
    df.columns = df.columns.set_names(['symbol', 'field'])
    return df.sort_index().apply(pd.to_numeric, errors='coerce')


def price_panel(pd, frame, source):
    """One price per tradable symbol: adj_close > close > yes mid > price > value."""
    out = {}
    fields = set(frame.columns.get_level_values('field'))
    for symbol in dict.fromkeys(frame.columns.get_level_values('symbol')):
        col = None
        if source in ('kalshi', 'polymarket') and {'yes_bid', 'yes_ask'} <= fields:
            bid, ask = frame[(symbol, 'yes_bid')], frame[(symbol, 'yes_ask')]
            col = ((bid + ask) / 2).where(bid.notna() & ask.notna())
            for f in ('price', 'close', 'yes_price'):
                if (symbol, f) in frame:
                    col = col.fillna(frame[(symbol, f)])
        else:
            for f in PRICE_FIELDS:
                if (symbol, f) in frame and frame[(symbol, f)].notna().any():
                    col = frame[(symbol, f)]
                    break
        if col is None:
            raise ValueError(f'No price field for tradable symbol {symbol}; request one of: {", ".join(PRICE_FIELDS)}')
        out[symbol] = col
    return pd.DataFrame(out)


def periods_per_year(index):
    if len(index) < 3:
        return 252.0
    years = (index[-1] - index[0]).total_seconds() / (365.25 * 86400)
    return (len(index) - 1) / years if years > 0 else 252.0


def downsample(rows):
    if len(rows) <= MAX_POINTS:
        return rows
    step = len(rows) / MAX_POINTS
    picked = [rows[int(i * step)] for i in range(MAX_POINTS)]
    picked[-1] = rows[-1]
    return picked


def live(np, pd, job, weights, prices, sym_source, log):
    """Live (paper) mode: report only the decision on the newest bar and the newest observed prices.

    The target held on the last bar of the tradable timeline is built exactly as the backtest builds it (NaN is
    flat, missing rows hold the previous target). The API stores it as the decision and fills it at the prices
    of the NEXT tick, so this decision never trades at a price it has seen."""
    try:
        timeline = prices.index
        target = weights.reindex(columns=prices.columns).fillna(0.0)
        target = target.reindex(timeline.union(target.index)).ffill().reindex(timeline).fillna(0.0)
        last_px = prices.ffill().iloc[-1]
        decided = target.iloc[-1]
        out_prices, price_at = {}, {}
        for s in prices.columns:
            at = prices[s].last_valid_index()
            p = float(last_px[s]) if at is not None else float('nan')
            if math.isfinite(p) and p > 0:
                out_prices[s] = p
                price_at[s] = at.isoformat()
        write({'ok': True, 'live': {
            'data_at': timeline[-1].isoformat(),
            'weights': {s: round(float(decided[s]), 6) for s in prices.columns if abs(float(decided[s])) > 1e-9},
            'prices': out_prices,
            'price_at': price_at,
            'symbols': [str(s) for s in prices.columns],
            'kalshi': [str(s) for s in prices.columns if sym_source.get(s) == 'kalshi'],
        }, 'log': log.getvalue()[:20000]})
    except Exception as e:  # noqa: BLE001
        fail('live', str(e), traceback.format_exc())


def main():
    try:
        with open(os.path.join(WORK, 'job.json')) as f:
            job = json.load(f)
        with open(os.path.join(WORK, 'script.py')) as f:
            source = f.read()
    except Exception as e:  # noqa: BLE001
        fail('setup', f'Could not read the job: {e}')
    limits(job)
    os.environ.update({'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    try:
        import numpy as np
        import pandas as pd
        import scipy  # noqa: F401  preload so member imports read nothing new from disk
        import scipy.stats  # noqa: F401
        import statsmodels.api  # noqa: F401
        import sklearn  # noqa: F401
    except Exception as e:  # noqa: BLE001
        fail('setup', f'Python packages failed to load: {e}')

    # ------------------------------------------------------------ data
    data, tradable, sources = {}, {}, {}
    try:
        for d in job['datasets']:
            frame = load_frame(pd, os.path.join(WORK, 'data', d['file']))
            data[d['name']] = frame
            sources[d['name']] = d['source']
            if d.get('tradable'):
                tradable[d['name']] = frame
    except Exception as e:  # noqa: BLE001
        fail('data', f'Could not load the data: {e}', traceback.format_exc())
    if not tradable:
        fail('data', 'No tradable data: mark at least one DATA entry tradable')

    params = dict(job.get('params') or {})
    namespace = {'__name__': 'strategy', '__file__': 'strategy.py', '__builtins__': __builtins__}
    code = compile(source, 'strategy.py', 'exec')
    import linecache
    linecache.cache['strategy.py'] = (len(source), None, source.splitlines(True), 'strategy.py')
    import builtins
    import io
    log = io.StringIO()

    def safe_print(*args, **kwargs):
        if log.tell() < 20000:
            kwargs.pop('file', None)
            builtins.print(*args, file=log, **kwargs)
    namespace['print'] = safe_print

    # From here on member code can run: lock the process down first.
    guard([sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.__file__),
           os.path.dirname(np.__file__), os.path.dirname(pd.__file__)] + list(sys.path))
    try:
        exec(code, namespace)  # noqa: S102 - this is the sandbox
        fn = namespace.get('positions')
        if not callable(fn):
            fail('script', 'positions(data, params) is not defined')
        weights = fn({k: v.copy() for k, v in data.items()}, params)
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        tb = traceback.extract_tb(e.__traceback__)
        mine = [f'line {fr.lineno} in {fr.name}: {fr.line}' for fr in tb if fr.filename == 'strategy.py']
        fail('script', f'{type(e).__name__}: {e}', '\n'.join(mine[-6:]))
    signal.alarm(0)

    # ------------------------------------------------------------ check the output
    try:
        sym_source = {}
        prices = []
        for name, frame in tradable.items():
            p = price_panel(pd, frame, sources[name])
            for s in p.columns:
                sym_source[s] = sources[name]
            prices.append(p)
        prices = pd.concat(prices, axis=1).sort_index()
        prices = prices.loc[:, ~prices.columns.duplicated()]
        if isinstance(weights, pd.Series):
            if prices.shape[1] != 1:
                raise ValueError('positions() returned a Series; return a DataFrame with one column per tradable symbol')
            weights = weights.to_frame(prices.columns[0])
        if not isinstance(weights, pd.DataFrame):
            raise ValueError(f'positions() must return a pandas DataFrame, got {type(weights).__name__}')
        if isinstance(weights.columns, pd.MultiIndex):
            raise ValueError('positions() columns must be plain symbols, not (symbol, field) pairs')
        weights.columns = [str(c) for c in weights.columns]
        extra = sorted(set(weights.columns) - set(prices.columns))
        if extra:
            raise ValueError(f'positions() returned symbols that are not tradable: {", ".join(extra[:8])}')
        if not isinstance(weights.index, pd.DatetimeIndex):
            raise ValueError('positions() index must be the data timestamps (a DatetimeIndex)')
        weights.index = weights.index.tz_localize('UTC') if weights.index.tz is None else weights.index.tz_convert('UTC')
        weights = weights[~weights.index.duplicated(keep='last')].sort_index().astype(float)
        all_index = None
        for frame in data.values():
            all_index = frame.index if all_index is None else all_index.union(frame.index)
        outside = weights.index.difference(all_index)
        if len(outside):
            raise ValueError(f'positions() has {len(outside)} timestamps that are not in the data, e.g. {outside[0]}')
        values = weights.to_numpy()
        if np.isinf(values).any():
            raise ValueError('positions() returned infinite weights')
        max_lev = float(job.get('max_leverage', 2.0))
        gross = np.nansum(np.abs(values), axis=1)
        if len(gross) and gross.max() > max_lev + 1e-9:
            at = weights.index[int(np.argmax(gross))]
            raise ValueError(f'Gross exposure {gross.max():.2f} exceeds the {max_lev:g}x limit at {at}')
    except Exception as e:  # noqa: BLE001
        fail('output', str(e))

    if job.get('mode') == 'live':
        live(np, pd, job, weights, prices, sym_source, log)
        return

    # ------------------------------------------------------------ simulate
    try:
        start = pd.Timestamp(job['start'], tz='UTC') if job.get('start') else None
        end = pd.Timestamp(job['end'], tz='UTC') + pd.Timedelta(days=1) if job.get('end') else None
        target = weights.reindex(columns=prices.columns).fillna(0.0)
        timeline = prices.index
        target = target.reindex(timeline.union(target.index)).ffill().reindex(timeline).fillna(0.0)
        px = prices.ffill()
        if start is not None:
            keep = timeline >= start
            target, px = target[keep], px[keep]
        if end is not None:
            keep = px.index < end
            target, px = target[keep], px[keep]
        px = px.dropna(how='all')
        target = target.reindex(px.index)
        if len(px) < 3:
            raise ValueError('Fewer than 3 bars of tradable prices in the backtest window')
        P = px.to_numpy(dtype=float)
        W = target.to_numpy(dtype=float)
        n, k = P.shape
        cost = (float(job.get('fee_bps', 1.0)) + float(job.get('slippage_bps', 5.0))) / 1e4
        slip = float(job.get('slippage_bps', 5.0)) / 1e4
        kalshi = np.array([sym_source.get(s) == 'kalshi' for s in px.columns])
        capital = float(job.get('capital', 100_000.0))

        equity = np.empty(n)
        held = np.zeros(k)
        last_target = np.zeros(k)
        band = float(job.get('rebalance_band', 0.05))
        pending = None  # target decided on the previous bar, filled on this bar
        eq = capital
        fees = 0.0
        traded = 0.0
        fills = []
        exposure = np.zeros(n)
        rets = np.zeros(n)
        for t in range(n):
            if t > 0:
                prev, cur = P[t - 1], P[t]
                r = np.where(np.isfinite(prev) & np.isfinite(cur) & (prev > 0), cur / np.where(prev > 0, prev, 1) - 1, 0.0)
                gain = float(np.dot(held, r))
                growth = 1 + gain
                eq_before = eq
                eq = eq * growth
                if eq <= 0:
                    eq = 0.0
                    held[:] = 0
                else:
                    held = held * (1 + r) / growth
                rets[t] = eq / eq_before - 1 if eq_before > 0 else 0.0
            if pending is not None and eq > 0:
                cur = P[t]
                tradeable = np.isfinite(cur) & (cur > 0)
                changed = np.abs(pending - last_target) > 1e-9
                drifted = np.abs(pending - held) > band
                delta = np.where(tradeable & (changed | drifted), pending - held, 0.0)
                notional = np.abs(delta) * eq
                rate = np.where(kalshi, 0.07 * (1 - np.clip(np.where(delta >= 0, cur, 1 - cur), 0, 1)) + slip, cost)
                fee = float(np.dot(notional, rate))
                if notional.sum() > 1e-9:
                    for j in np.nonzero(np.abs(delta) > 1e-6)[0]:
                        fills.append((t, j, float(delta[j]), float(cur[j]), float(notional[j] * rate[j])))
                eq_before_fee = eq
                eq -= fee
                fees += fee
                traded += float(notional.sum())
                # The fee comes out of equity; filled symbols sit at their targets.
                held = np.where(delta != 0, pending, held * (eq_before_fee / eq if eq > 0 else 0))
                last_target = np.where(tradeable, pending, last_target)
                if t > 0:
                    rets[t] = (1 + rets[t]) * (eq / eq_before_fee) - 1
            pending = W[t]
            exposure[t] = float(np.abs(held).sum())
            equity[t] = eq

        idx = px.index
        ppy = periods_per_year(idx)
        r = rets[1:]
        years = (idx[-1] - idx[0]).total_seconds() / (365.25 * 86400)
        total = equity[-1] / capital - 1
        cagr = (equity[-1] / capital) ** (1 / years) - 1 if years > 0 and equity[-1] > 0 else None
        sd = float(np.std(r, ddof=1)) if len(r) > 2 else 0.0
        sharpe = float(np.mean(r) / sd * math.sqrt(ppy)) if sd > 0 else None
        ci = None
        if sd > 0 and len(r) >= 30:
            rng = np.random.default_rng(7)
            block = max(1, int(round(len(r) ** (1 / 3))))
            nb = int(math.ceil(len(r) / block))
            sims = []
            for _ in range(400):
                starts = rng.integers(0, len(r) - block + 1, nb)
                sample = np.concatenate([r[s:s + block] for s in starts])[:len(r)]
                s_sd = sample.std(ddof=1)
                if s_sd > 0:
                    sims.append(sample.mean() / s_sd * math.sqrt(ppy))
            if sims:
                ci = [float(np.percentile(sims, 5)), float(np.percentile(sims, 95))]
        peak = np.maximum.accumulate(equity)
        dd = equity / peak - 1
        trough = int(np.argmin(dd))
        bench = None
        p0 = px.bfill().iloc[0].to_numpy(dtype=float)
        valid = np.isfinite(p0) & (p0 > 0)
        if valid.any():
            rel = px.ffill().to_numpy(dtype=float)[:, valid] / p0[valid]
            bench = np.nanmean(rel, axis=1) * capital
        metrics = {
            'total_return': float(total),
            'cagr': None if cagr is None else float(cagr),
            'sharpe': sharpe,
            'sharpe_ci90': ci,
            'volatility': float(sd * math.sqrt(ppy)) if sd > 0 else 0.0,
            'max_drawdown': float(dd.min()),
            'max_drawdown_at': idx[trough].isoformat(),
            'trades': len(fills),
            'turnover': float(traded / np.mean(equity) / years) if years > 0 and np.mean(equity) > 0 else None,
            'exposure': float(np.mean(exposure)),
            'fees_paid': float(fees),
            'final_equity': float(equity[-1]),
            'benchmark_return': None if bench is None else float(bench[-1] / capital - 1),
            'bars': int(n),
            'periods_per_year': float(ppy),
        }
        rows = [[idx[t].isoformat(), round(float(equity[t]), 2), round(float(dd[t]), 6),
                 None if bench is None or not np.isfinite(bench[t]) else round(float(bench[t]), 2)] for t in range(n)]
        cols = list(px.columns)
        trades = [{'at': idx[t].isoformat(), 'symbol': cols[j], 'delta': round(d, 6), 'price': round(p, 6),
                   'cost': round(c, 2)} for t, j, d, p, c in fills[-200:]]
        last = {cols[j]: round(float(held[j]), 4) for j in range(k) if abs(held[j]) > 1e-6}
        write({'ok': True, 'metrics': metrics, 'equity': downsample(rows), 'trades': trades, 'positions': last,
               'period': {'start': idx[0].isoformat(), 'end': idx[-1].isoformat()},
               'symbols': cols, 'log': log.getvalue()[:20000]})
    except Exception as e:  # noqa: BLE001
        fail('simulate', str(e), traceback.format_exc())


if __name__ == '__main__':
    main()
