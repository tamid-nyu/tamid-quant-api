"""The strategy-writing agent: one TAMID one-pager in, one interface-v1 strategy script out.

Routes, first match wins:
- ANTHROPIC_API_KEY: Claude Opus 5.5 on the Anthropic API.
- DEEPSEEK_API_KEY: DeepSeek (deepseek-chat) on DeepSeek's Anthropic-compatible API.
- otherwise the Vercel AI Gateway, authenticated with the function's OIDC token (no stored key).
AGENT_MODEL overrides the model name on any route.

The model looks real symbols up (search_symbols, check_symbols) before it writes DATA. After it saves,
every DATA symbol is checked against its source; symbols that do not pull go back to the model with
real candidates, for a bounded number of rounds. A symbol that still does not pull is saved as
unresolved in review, so the draft shows that data row as missing with candidates to swap in.
"""
import copy
import json
import os
import re
import time
import requests
from studio import interface, symbols

GATEWAY_URL = 'https://ai-gateway.vercel.sh/v1/messages'
ANTHROPIC_URL = 'https://api.anthropic.com/v1/messages'
GATEWAY_MODEL = 'anthropic/claude-opus-5.5'
ANTHROPIC_MODEL = 'claude-opus-5-5'
DEEPSEEK_URL = 'https://api.deepseek.com/anthropic/v1/messages'
DEEPSEEK_MODEL = 'deepseek-chat'
MAX_TOKENS = 16000
DEEPSEEK_MAX_TOKENS = 8000  # deepseek-chat's output cap
LOOKUP_MAX_TOKENS = 1500
# The whole write must finish inside the function's maxDuration (vercel.json: 300 s) with room for the DB.
BUDGET_S = float(os.getenv('AGENT_BUDGET_S', '250'))
MAX_LOOKUPS = 8      # model turns spent on searches before save_strategy is forced
INTERFACE_REPAIRS = 2
DATA_ROUNDS = 2      # rounds of "these symbols do not pull, here are real ones"
SAVE_HEADROOM_S = 130  # a full save_strategy reply can take this long; stop searching before then
FIX_HEADROOM_S = 45
MAX_TURNS = 20       # hard stop on model turns, whatever the model does
TRIAL_HEADROOM_S = 40  # a dry run of the script in the sandbox (data pull + run) fits in this
TRIAL_WALL_S = 60
RUN_REPAIRS = 4      # dry-run repairs (crashes, never taking a position) while time allows
RUN_REPAIR_HEADROOM_S = 60
TRIAL_STAGES = ('setup', 'script', 'output')  # failures the script's own code causes


class AgentUnavailable(RuntimeError):
    """The model cannot be reached with this deployment's credentials (no key, no gateway credit)."""


class AgentFailed(RuntimeError):
    pass


ONE_PAGER_FORMAT = """A TAMID Quant strategy one-pager has these parts:
- Header: strategy name, date, presenter.
- The Idea At a Glance: the thesis in a paragraph, and a side panel with Asset Class, Strategy Type,
  Direction, Holding Period, Universe.
- Trading Strategy / Mathematical Framework: Core Model, Signal Construction (with the formula),
  Entry / Exit Logic (exact thresholds, sizing, stops, rebalance timing).
- Data Requirements: each dataset and its source.
- Key Parameters: lookbacks, thresholds, rebalance and re-fit schedules.
- Key Assumptions, Key Risks, Open Questions.
A weak one-pager has formulas pasted in the wrong place or garbled, thresholds that disagree between
sections, no stop-loss or exit rule, data with no source, or no rule for how big a position is."""

SYSTEM = f"""You are the TAMID Quant strategy engineer. A TAMID member gives you their strategy one-pager.
You write the strategy as one Python script that follows the TAMID Quant script interface v1 exactly,
so the platform's backtester can run it later without any edits.

{ONE_PAGER_FORMAT}

Script interface v1:
- Top-level DATA: a list literal of data requests. Keys: {json.dumps(interface.DATA_FIELDS)}.
  source is one of {json.dumps(list(interface.SOURCES))}; frequency is one of {json.dumps(interface.FREQUENCIES)}.
  Request enough history for every warm-up window (start date). Mark traded instruments "tradable": True.
- Top-level PARAMS: a dict literal holding every number from Key Parameters and Entry/Exit Logic.
- DATA and PARAMS are plain literals the platform reads without running the script: symbols and fields
  are lists of strings written out in full; no variables, joins, comprehensions or function calls.
- def positions(data, params) -> pandas.DataFrame.
{interface.SPEC['contract']}
- Allowed imports: {', '.join(interface.SPEC['allowed_imports'])}. Nothing else (no I/O, no network, no os/sys).

How to write it:
- Implement what the one-pager says, in its order: signal construction, then entry/exit, then sizing and stops.
- Every threshold and window comes from PARAMS, never a literal inside positions().
- Re-fit models (regressions, HMMs, GARCH) only on data before each decision date: walk forward, never
  fit on the full sample. Prefer simple, fast numpy/pandas/statsmodels code over clever code.
- Where the one-pager is silent or contradictory, pick the most standard choice, implement it, and
  record it under review.assumptions. Never invent a data source that is not in SOURCES; when the
  one-pager needs one, use the closest source and say so in review.assumptions.

Symbols (every DATA symbol must exist and pull):
- Look symbols up before you write DATA: search_symbols finds real Kalshi market tickers, Polymarket
  market slugs, Yahoo tickers, Coinbase products and FRED series; check_symbols confirms they pull
  from your start date. Never invent, guess or "construct" a ticker or slug.
- Kalshi symbols are market tickers from search results (they contain a dash, e.g.
  KXGOVTSHUTDOWN-26OCT01), never series or event names. Kalshi and Polymarket markets live weeks or
  months: for a factor across the backtest, use several real markets (settled ones hold the history),
  set start no earlier than the history you need, and let positions() handle gaps (forward-fill or
  skip days with no value).
- Fields each source has: {'; '.join(f"{k}: {', '.join(sorted(v))}" for k, v in symbols.FIELDS.items())}.
- When a market the one-pager names does not exist, use the closest real one and record the
  substitution in review.assumptions; when nothing close exists, leave it out and list it in
  review.missing. A handful of searches is enough; then call save_strategy.
- Short comments that tie each block to the one-pager section it implements.
- Fill review.missing with one-pager sections that are absent or too vague to implement as written,
  and review.questions with what the member should decide.
Return the result only by calling save_strategy (fix_symbols only when asked to fix symbols)."""

SOURCE_ENUM = list(symbols.SEARCHABLE)
SEARCH_TOOL = {
    'name': 'search_symbols',
    'description': 'Find real symbols by keywords. kalshi: market tickers (open and settled) with open/close dates; '
                   'polymarket: market slugs; yahoo: tickers; coinbase: product ids; fred: series ids.',
    'input_schema': {
        'type': 'object', 'additionalProperties': False, 'required': ['source', 'query'],
        'properties': {'source': {'type': 'string', 'enum': SOURCE_ENUM},
                       'query': {'type': 'string', 'description': 'A few keywords, e.g. "government shutdown"'},
                       'limit': {'type': 'integer', 'minimum': 1, 'maximum': 25}},
    },
}
CHECK_TOOL = {
    'name': 'check_symbols',
    'description': 'Check that symbols pull for a source, frequency and start date. Returns each symbol\'s first '
                   'and last date, or why it does not pull.',
    'input_schema': {
        'type': 'object', 'additionalProperties': False, 'required': ['source', 'symbols', 'start'],
        'properties': {'source': {'type': 'string', 'enum': SOURCE_ENUM},
                       'symbols': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 40},
                       'frequency': {'type': 'string', 'enum': interface.FREQUENCIES},
                       'start': {'type': 'string', 'description': 'YYYY-MM-DD'},
                       'end': {'type': ['string', 'null']}},
    },
}
FIX_TOOL = {
    'name': 'fix_symbols',
    'description': 'Swap symbols in the saved script for real ones (every quoted occurrence of old becomes new). '
                   'An empty new removes the symbol from DATA, only when positions() does not name it. Use '
                   'save_strategy instead when the script itself has to change.',
    'input_schema': {
        'type': 'object', 'additionalProperties': False, 'required': ['replacements'],
        'properties': {
            'replacements': {'type': 'array', 'items': {
                'type': 'object', 'additionalProperties': False, 'required': ['old', 'new'],
                'properties': {'old': {'type': 'string'}, 'new': {'type': 'string'},
                               'note': {'type': 'string', 'description': 'What was substituted and why'}}}},
            'missing': {'type': 'array', 'items': {
                'type': 'object', 'additionalProperties': False, 'required': ['section', 'detail'],
                'properties': {'section': {'type': 'string'}, 'detail': {'type': 'string'}}}},
        },
    },
}

EDIT_TOOL = {
    'name': 'edit_script',
    'description': 'Fix the saved script by replacing exact snippets (each old must appear exactly once). Cheaper '
                   'than resending the whole script with save_strategy.',
    'input_schema': {
        'type': 'object', 'additionalProperties': False, 'required': ['edits'],
        'properties': {'edits': {'type': 'array', 'items': {
            'type': 'object', 'additionalProperties': False, 'required': ['old', 'new'],
            'properties': {'old': {'type': 'string'}, 'new': {'type': 'string'}}}}},
    },
}

TOOL = {
    'name': 'save_strategy',
    'description': 'Save the strategy written from the one-pager.',
    'input_schema': {
        'type': 'object',
        'additionalProperties': False,
        'required': ['name', 'summary', 'thesis', 'at_a_glance', 'script', 'review'],
        'properties': {
            'name': {'type': 'string', 'description': 'Strategy name, as on the one-pager'},
            'summary': {'type': 'string', 'description': 'One sentence, under 160 characters'},
            'thesis': {'type': 'string', 'description': 'The idea in 2-4 sentences'},
            'at_a_glance': {
                'type': 'object',
                'additionalProperties': False,
                'properties': {k: {'type': 'string'} for k in
                               ('asset_class', 'strategy_type', 'direction', 'holding_period', 'universe')},
            },
            'script': {'type': 'string', 'description': 'The complete Python script (interface v1)'},
            'review': {
                'type': 'object',
                'additionalProperties': False,
                'required': ['missing', 'assumptions', 'questions'],
                'properties': {
                    'missing': {'type': 'array', 'items': {
                        'type': 'object', 'additionalProperties': False, 'required': ['section', 'detail'],
                        'properties': {'section': {'type': 'string'}, 'detail': {'type': 'string'}}}},
                    'assumptions': {'type': 'array', 'items': {'type': 'string'}},
                    'questions': {'type': 'array', 'items': {'type': 'string'}},
                },
            },
        },
    },
}


def route(oidc_token=None):
    key = os.getenv('ANTHROPIC_API_KEY')
    if key:
        return ANTHROPIC_URL, {'x-api-key': key}, os.getenv('AGENT_MODEL') or ANTHROPIC_MODEL
    key = os.getenv('DEEPSEEK_API_KEY')
    if key:
        return DEEPSEEK_URL, {'x-api-key': key}, os.getenv('AGENT_MODEL') or DEEPSEEK_MODEL
    token = oidc_token or os.getenv('AI_GATEWAY_API_KEY') or os.getenv('VERCEL_OIDC_TOKEN')
    if not token:
        try:
            from vercel.oidc import get_vercel_oidc_token
            token = get_vercel_oidc_token()
        except Exception:
            token = None
    if not token:
        raise AgentUnavailable('No model credentials: no AI Gateway OIDC token and no ANTHROPIC_API_KEY')
    return GATEWAY_URL, {'Authorization': f'Bearer {token}'}, os.getenv('AGENT_MODEL') or GATEWAY_MODEL


ADVISORY_CHECKS = ('data_used',)


def runnable(checks):
    """The checks a backtest needs (all but the advisory ones) pass."""
    return bool(checks) and all(c['ok'] for c in checks if c['id'] not in ADVISORY_CHECKS)


def grade(tried):
    """How well a dry run went: 2 traded, 1 ran but never held a position, 0 failed or not run."""
    if not tried or not tried.get('ok'):
        return 0
    m = tried.get('metrics') or {}
    return 2 if m.get('trades') or m.get('exposure') else 1


def _timeout(deadline, floor=20):
    return max(floor, min(280, deadline - time.time()))


def call(messages, oidc_token=None, post=None, tools=None, choice=None, max_tokens=None, timeout=280):
    """One model turn. Returns (model, content blocks, usage)."""
    url, auth, model = route(oidc_token)
    cap = DEEPSEEK_MAX_TOKENS if url == DEEPSEEK_URL else MAX_TOKENS
    body = {'model': model, 'max_tokens': min(max_tokens or cap, cap), 'system': SYSTEM, 'messages': messages,
            'tools': tools or [TOOL]}
    if choice:
        body['tool_choice'] = {'type': 'tool', 'name': choice}
    r = (post or requests.post)(url, json=body, timeout=timeout,
                                headers={**auth, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'})
    if r.status_code >= 400:
        text = r.text[:500]
        if r.status_code in (401, 402, 403) or 'Free tier' in text or 'credit' in text.lower():
            raise AgentUnavailable(f'Model access refused ({r.status_code}): {text}')
        raise AgentFailed(f'Model call failed ({r.status_code}): {text}')
    data = r.json()
    return model, data.get('content') or [], data.get('usage') or {}


def _result(block, value, error=False):
    text = value if isinstance(value, str) else json.dumps(value, default=str)[:12000]
    return {'type': 'tool_result', 'tool_use_id': block['id'], 'content': text, **({'is_error': True} if error else {})}


def _lookup(block, lookup, cache):
    args = block.get('input') or {}
    if block.get('name') == 'search_symbols':
        return lookup.search(args.get('source'), args.get('query'), args.get('limit') or 10)
    return lookup.check(args.get('source'), args.get('symbols'), args.get('frequency') or '1d',
                        args.get('start'), args.get('end'), cache=cache)


def _quoted(symbol):
    return re.compile(r'(["\'])' + re.escape(symbol) + r'\1')


def apply_fix(out, fix):
    """Apply fix_symbols to a saved result. Returns (new result, problems with the fix itself)."""
    out = copy.deepcopy(out)
    script, errors, notes = out.get('script') or '', [], []
    for rep in fix.get('replacements') or []:
        old, new = str(rep.get('old') or '').strip(), str(rep.get('new') or '').strip()
        if not old or not _quoted(old).search(script):
            errors.append(f'{old!r} is not in the script')
            continue
        if new:
            script = _quoted(old).sub(lambda m: m.group(1) + new + m.group(1), script)
        else:
            spec = interface.check(script)[1] or []
            for item in spec:
                if isinstance(item, dict) and old in (item.get('symbols') or []):
                    item['symbols'] = [x for x in item['symbols'] if x != old]
            if any(isinstance(i, dict) and not i.get('symbols') for i in spec):
                errors.append(f'Removing {old} leaves a DATA entry with no symbols; rewrite with save_strategy')
                continue
            script = interface.replace_literal(script, 'DATA', spec)
        notes.append(rep.get('note') or (f'Used {new} in place of {old}, which does not exist' if new
                                         else f'Dropped {old}, which does not exist'))
    review = out.setdefault('review', {})
    review['assumptions'] = list(review.get('assumptions') or []) + notes
    review['missing'] = list(review.get('missing') or []) + list(fix.get('missing') or [])
    out['script'] = script
    return out, errors


def apply_edits(out, edits):
    """Apply edit_script to a saved result. Returns (new result, problems with the edits)."""
    out, errors = copy.deepcopy(out), []
    script = out.get('script') or ''
    for e in edits.get('edits') or []:
        old, new = str(e.get('old') or ''), str(e.get('new') or '')
        n = script.count(old) if old else 0
        if n != 1:
            errors.append(f'edit_script: {"not found" if n == 0 else f"found {n} times"}: {old[:80]!r}')
            continue
        script = script.replace(old, new, 1)
    out['script'] = script
    return out, errors


def data_feedback(problems, lookup):
    """The tool_result text for symbols that do not pull, with real candidates for each."""
    lines = ['These DATA symbols do not pull:']
    for p in problems:
        if p['symbol'] is None:
            lines.append(f"- DATA {p['name']!r} ({p['source']}): {p['detail']}")
            continue
        p['candidates'] = lookup.candidates(p)
        found = '; '.join(f"{c['symbol']} ({c.get('title', '')[:70]}"
                          f"{', ' + c['opened'] + ' to ' + str(c.get('closes')) if c.get('opened') else ''})"
                          for c in p['candidates']) or 'none found; search with other words'
        lines.append(f"- {p['source']} {p['symbol']} in DATA {p['name']!r}: {p['detail']}. Real candidates: {found}")
    lines.append('Swap each for the closest real symbol with fix_symbols (search first if none fits), or call '
                 'save_strategy with the full result if the script must change. Never invent a symbol.')
    return '\n'.join(lines)


def write(one_pager_text, oidc_token=None, post=None, lookup=None, trial=None):
    """Return a dict with the strategy fields plus checks, model and token usage.

    trial(script, wall) runs the script once on its real data in the sandbox and returns the runner's
    result; a crash goes back to the model for one repair."""
    lookup = lookup or symbols
    started = time.time()
    deadline = started + BUDGET_S
    left = lambda: deadline - time.time()  # noqa: E731
    messages = [{'role': 'user', 'content': f'<one_pager>\n{one_pager_text}\n</one_pager>\n\n'
                                            'Look up the real symbols you need, then write the strategy script '
                                            'for this one-pager.'}]
    usage = {'input_tokens': 0, 'output_tokens': 0}
    model, out, checks, data_spec, params = None, None, [], None, None
    problems, cache = [], {}
    lookups = repairs = rounds = since = turns = trials = run_repairs = 0
    tried = None  # the last dry run's result
    best = None   # the last saved version whose script can run, if a later edit breaks it
    proven = (None, None)  # the version whose dry run went best, with that dry run
    trace = []    # one compact entry per turn, printed to the function log
    fixing = False  # a round is open: the model owes a fix (fix_symbols / edit_script) or save_strategy
    owed, edit_retries = 'fix_symbols', 0
    try:
        while turns < MAX_TURNS:
            turns += 1
            if out is None:
                force = 'save_strategy' if (lookups >= MAX_LOOKUPS or left() < SAVE_HEADROOM_S
                                            or turns >= MAX_TURNS - 1) else None
                tools = [SEARCH_TOOL, CHECK_TOOL, TOOL]
            else:
                force = owed if fixing and (since >= 3 or left() < FIX_HEADROOM_S) else None
                tools = [SEARCH_TOOL, CHECK_TOOL, FIX_TOOL, EDIT_TOOL, TOOL]
            try:
                model, content, u = call(messages, oidc_token, post, tools=tools, choice=force,
                                         max_tokens=LOOKUP_MAX_TOKENS if force == 'fix_symbols' else None,
                                         timeout=_timeout(deadline))
            except (AgentFailed, requests.RequestException):
                if out is None:
                    raise
                break  # a repair turn failed or ran out of time: keep the last saved strategy
            for k in usage:
                usage[k] += int(u.get(k) or 0)
            uses = [b for b in content if b.get('type') == 'tool_use']
            trace.append({'turn': turns, 'force': force, 's': round(time.time() - started),
                          'out': u.get('output_tokens'), 'tools': [b.get('name') for b in uses]})
            if not uses:
                if out is not None and not fixing:
                    break
                messages += [{'role': 'assistant', 'content': content or [{'type': 'text', 'text': '…'}]},
                             {'role': 'user', 'content': 'Call save_strategy with the full result.' if out is None
                              else 'Call fix_symbols or save_strategy.'}]
                lookups, since = lookups + 1, since + 1
                continue
            results, final = [], None
            for b in uses:
                if b.get('name') in ('search_symbols', 'check_symbols'):
                    results.append(_result(b, _lookup(b, lookup, cache)))
                elif b.get('name') in ('save_strategy', 'fix_symbols', 'edit_script') and final is None:
                    final = b
                else:
                    results.append(_result(b, 'Ignored: one save_strategy, fix_symbols or edit_script per turn.', True))
            if final is None:
                lookups, since = lookups + 1, since + 1
                messages += [{'role': 'assistant', 'content': content}, {'role': 'user', 'content': results}]
                continue
            if final['name'] == 'save_strategy':
                candidate, fix_errors = dict(final.get('input') or {}), []
                if not candidate.get('script'):
                    # A reply cut off at the output cap can arrive without its script: never save that.
                    cut = ['save_strategy arrived without a script (the reply may have been cut off). Call '
                           'save_strategy again with the complete script and a short review.']
                    if out is None:
                        candidate, fix_errors = None, cut
                    else:
                        candidate = {**out, **{k: v for k, v in candidate.items() if v}, 'script': out.get('script')}
            elif out is None:
                candidate, fix_errors = None, ['Nothing is saved yet; call save_strategy first']
            elif final['name'] == 'edit_script':
                candidate, fix_errors = apply_edits(out, final.get('input') or {})
            else:
                candidate, fix_errors = apply_fix(out, final.get('input') or {})
            if candidate is not None:
                out, tried = candidate, None
            script = (out or {}).get('script') or ''
            checks, data_spec, params = interface.check(script)
            if out is not None and runnable(checks):
                best = copy.deepcopy(out)
            feedback = None
            if out is None:
                feedback = fix_errors[0]
                lookups += 1
            else:
                parts = []
                if not interface.passed(checks) and repairs < INTERFACE_REPAIRS and left() > SAVE_HEADROOM_S / 2:
                    repairs += 1
                    failed = [f"{c['id']}: {c['detail']}" for c in checks if not c['ok']]
                    owed = 'save_strategy'
                    parts.append('The script failed interface checks:\n' + '\n'.join(failed)
                                 + '\nFix them and call save_strategy again with the full result.')
                # Data is checked whenever the script can run, even while an advisory check (data_used) fails.
                problems = lookup.validate(data_spec, cache) if runnable(checks) and data_spec else []
                if problems and (parts or rounds < DATA_ROUNDS and left() > FIX_HEADROOM_S):
                    rounds += 0 if parts else 1
                    parts.append(data_feedback(problems, lookup))
                    owed = 'fix_symbols'
                if fix_errors and not parts and final['name'] != 'save_strategy' and edit_retries < 1 \
                        and left() > FIX_HEADROOM_S:
                    edit_retries += 1  # the fix did not apply: say why once, before spending a dry run
                    parts.append('\n'.join(fix_errors) + '\nUse exact snippets copied from the saved script.')
                    fix_errors = []
                if trial and not parts and not problems and runnable(checks) and trials < RUN_REPAIRS + 1 \
                        and left() > TRIAL_HEADROOM_S:
                    trials += 1
                    try:
                        tried = trial(script, int(min(TRIAL_WALL_S, left() - 20)))
                    except Exception as e:  # noqa: BLE001 - no sandbox means no dry run, not a failed draft
                        tried = {'ok': None, 'stage': 'sandbox', 'error': str(e)[:200]}
                    if tried and grade(tried) > grade(proven[1]):
                        proven = (copy.deepcopy(out), tried)
                    trace[-1]['trial'] = f"{tried.get('ok')} {tried.get('stage') or ''} {str(tried.get('error') or '')[:120]}"
                    m = (tried or {}).get('metrics') or {}
                    crashed = tried and tried.get('ok') is False and tried.get('stage') in TRIAL_STAGES
                    flat = tried and tried.get('ok') and m.get('bars') and not m.get('exposure') and not m.get('trades')
                    if (crashed or flat) and run_repairs < RUN_REPAIRS and left() > RUN_REPAIR_HEADROOM_S:
                        run_repairs += 1
                        owed = 'edit_script'
                        found = (f"failed at {tried['stage']}: {tried.get('error')}\n"
                                 f"{str(tried.get('detail') or '')[-1500:]}" if crashed else
                                 f"finished but never held a position in {m.get('bars')} bars (0 trades). Usual "
                                 'causes: a warm-up or training window longer than the data, NaNs that never clear '
                                 '(a factor panel with gaps needs forward-fill or dropping empty columns), or '
                                 'thresholds that can never trigger.')
                        parts.append(f'A dry run of the script on its real data {found}\n'
                                     'Fix it with edit_script (exact snippet replacements), or save_strategy '
                                     'with the full result if much has to change.')
                if fix_errors and parts:
                    parts.insert(0, '\n'.join(fix_errors))
                feedback = '\n\n'.join(parts) or None
            if feedback is None:
                break
            trace[-1]['feedback'] = feedback[:240]
            fixing, since = out is not None, 0
            messages += [{'role': 'assistant', 'content': content},
                         {'role': 'user', 'content': results + [_result(final, feedback, True)]}]
    except AgentUnavailable:
        raise
    except Exception:  # noqa: BLE001 - a lookup, dry run or repair problem never costs a saved draft
        if not (out or {}).get('script'):
            raise
        checks, data_spec, params = interface.check(out['script'])
        trace.append({'error': 'late error kept the draft'})
    if out is not None and best is not None and not runnable(checks):
        out = best  # a later edit broke a script that could run: keep the one that could
        checks, data_spec, params = interface.check(out['script'])
        trace.append({'kept': 'last runnable version'})
    if proven[0] is not None and grade(proven[1]) > grade(tried) and (tried is not None or grade(proven[1]) == 2):
        out, tried = proven  # a later repair made it worse (or left it untested): keep the proven version
        checks, data_spec, params = interface.check(out['script'])
        trace.append({'kept': 'best dry-run version'})
    print('agent-trace', json.dumps(trace, default=str)[:6000])
    out = out or {}
    review = copy.deepcopy(out.get('review') or {})
    try:
        problems = lookup.validate(data_spec, cache) if runnable(checks) and data_spec else []
    except Exception:  # noqa: BLE001 - a source being down leaves the draft unmarked, not unsaved
        problems = []
    if problems:
        unresolved = [{'name': p['name'], 'source': p['source'], 'symbol': p['symbol'], 'detail': p['detail'],
                       'candidates': [{k: c.get(k) for k in ('symbol', 'title', 'opened', 'closes') if c.get(k)}
                                      for c in (p.get('candidates') if 'candidates' in p else
                                                lookup.candidates(p) if left() > 10 else [])[:3]]}
                      for p in problems]
        if unresolved:
            review['unresolved'] = unresolved
            review['missing'] = list(review.get('missing') or []) + [
                {'section': 'Data Requirements',
                 'detail': f"{u['source']} {u['symbol'] or u['name']} does not pull: {u['detail']}"} for u in unresolved]
    if tried is not None:
        review['trial'] = {**{k: tried.get(k) for k in ('ok', 'stage', 'error')},
                           **{k: (tried.get('metrics') or {}).get(k) for k in ('bars', 'trades', 'exposure')}}
    return {
        'name': (out.get('name') or 'Untitled strategy')[:120],
        'summary': (out.get('summary') or '')[:300],
        'thesis': out.get('thesis') or '',
        'at_a_glance': out.get('at_a_glance') or {},
        'script': out.get('script') or '',
        'data_spec': data_spec or [],
        'params': params or {},
        'checks': checks,
        'review': review,
        'model': model,
        'usage': usage,
        'ms': int((time.time() - started) * 1000),
    }
