"""The strategy-writing agent: one TAMID one-pager in, one interface-v1 strategy script out.

Routes, first match wins:
- ANTHROPIC_API_KEY: Claude Opus 5.5 on the Anthropic API.
- DEEPSEEK_API_KEY: DeepSeek (deepseek-chat) on DeepSeek's Anthropic-compatible API.
- otherwise the Vercel AI Gateway, authenticated with the function's OIDC token (no stored key).
AGENT_MODEL overrides the model name on any route.
"""
import json
import os
import time
import requests
from studio import interface

GATEWAY_URL = 'https://ai-gateway.vercel.sh/v1/messages'
ANTHROPIC_URL = 'https://api.anthropic.com/v1/messages'
GATEWAY_MODEL = 'anthropic/claude-opus-5.5'
ANTHROPIC_MODEL = 'claude-opus-5-5'
DEEPSEEK_URL = 'https://api.deepseek.com/anthropic/v1/messages'
DEEPSEEK_MODEL = 'deepseek-chat'
MAX_TOKENS = 16000
DEEPSEEK_MAX_TOKENS = 8000  # deepseek-chat's output cap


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
- Short comments that tie each block to the one-pager section it implements.
- Fill review.missing with one-pager sections that are absent or too vague to implement as written,
  and review.questions with what the member should decide.
Return the result only by calling save_strategy."""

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


def call(messages, oidc_token=None, post=None):
    url, auth, model = route(oidc_token)
    body = {'model': model, 'max_tokens': DEEPSEEK_MAX_TOKENS if url == DEEPSEEK_URL else MAX_TOKENS,
            'system': SYSTEM, 'messages': messages,
            'tools': [TOOL], 'tool_choice': {'type': 'tool', 'name': 'save_strategy'}}
    r = (post or requests.post)(url, json=body, timeout=280,
                                headers={**auth, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'})
    if r.status_code >= 400:
        text = r.text[:500]
        if r.status_code in (401, 402, 403) or 'Free tier' in text or 'credit' in text.lower():
            raise AgentUnavailable(f'Model access refused ({r.status_code}): {text}')
        raise AgentFailed(f'Model call failed ({r.status_code}): {text}')
    data = r.json()
    block = next((b for b in data.get('content', []) if b.get('type') == 'tool_use'), None)
    if block is None:
        raise AgentFailed('The model did not return a strategy')
    return model, block, data.get('content', []), data.get('usage', {})


def write(one_pager_text, oidc_token=None, post=None):
    """Return a dict with the strategy fields plus checks, model and token usage."""
    started = time.time()
    messages = [{'role': 'user', 'content': f'<one_pager>\n{one_pager_text}\n</one_pager>\n\n'
                                            'Write the strategy script for this one-pager.'}]
    usage = {'input_tokens': 0, 'output_tokens': 0}
    for attempt in range(2):
        model, block, content, u = call(messages, oidc_token, post)
        for k in usage:
            usage[k] += int(u.get(k) or 0)
        out = block['input']
        script = out.get('script') or ''
        checks, data_spec, params = interface.check(script)
        if interface.passed(checks) or attempt == 1:
            break
        failed = [f"{c['id']}: {c['detail']}" for c in checks if not c['ok']]
        messages += [{'role': 'assistant', 'content': content},
                     {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': block['id'], 'is_error': True,
                                                   'content': 'The script failed interface checks:\n' + '\n'.join(failed)
                                                              + '\nFix them and call save_strategy again with the full result.'}]}]
    return {
        'name': (out.get('name') or 'Untitled strategy')[:120],
        'summary': (out.get('summary') or '')[:300],
        'thesis': out.get('thesis') or '',
        'at_a_glance': out.get('at_a_glance') or {},
        'script': script,
        'data_spec': data_spec or [],
        'params': params or {},
        'checks': checks,
        'review': out.get('review') or {},
        'model': model,
        'usage': usage,
        'ms': int((time.time() - started) * 1000),
    }
