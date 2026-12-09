"""Unit tests for the platform pieces that need no database: interface checks, one-pager text, agent loop."""
import copy
import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import agent, interface, onepager  # noqa: E402

FIX = Path(__file__).with_name('fixtures')


def ids(checks):
    return {c['id']: c['ok'] for c in checks}


def test_template_passes_every_check():
    checks, spec, params = interface.check(interface.TEMPLATE)
    assert interface.passed(checks), checks
    assert spec[0]['name'] == 'prices' and params == {'lookback': 200}


@pytest.mark.parametrize('bad, failing', [
    ('import os\n' + interface.TEMPLATE, 'imports'),
    (interface.TEMPLATE + '\nx = open("/etc/passwd")\n', 'sandbox'),
    (interface.TEMPLATE + '\nx = ().__class__.__bases__\n', 'sandbox'),
    (interface.TEMPLATE.replace('def positions(data: dict[str, pd.DataFrame], params: dict)', 'def positions(data)'), 'entrypoint'),
    (interface.TEMPLATE.replace('"source": "yahoo"', '"source": "bloomberg"'), 'data'),
    (interface.TEMPLATE.replace('"tradable": True', '"tradable": False'), 'data'),
    (interface.TEMPLATE.replace('PARAMS = {\n    "lookback": 200,\n}', 'PARAMS = dict(lookback=200)'), 'params'),
    ('def positions(:\n', 'syntax'),
])
def test_bad_scripts_fail_the_right_check(bad, failing):
    checks, _, _ = interface.check(bad)
    assert ids(checks)[failing] is False


def test_unused_dataset_is_flagged():
    script = interface.TEMPLATE.replace('PARAMS = {', 'PARAMS = {\n    "unused": 1,').replace(
        '"description": "Daily closes for the traded instrument",\n    },',
        '"description": "Daily closes for the traded instrument",\n    },\n    {"name": "vix", "source": "yahoo", '
        '"symbols": ["^VIX"], "fields": ["close"], "frequency": "1d", "start": "2015-01-01"},')
    checks, spec, _ = interface.check(script)
    assert [d['name'] for d in spec] == ['prices', 'vix']
    assert ids(checks)['data_used'] is False


def test_replace_literal_round_trips():
    new = interface.replace_literal(interface.TEMPLATE, 'PARAMS', {'lookback': 50, 'flag': True})
    checks, _, params = interface.check(new)
    assert interface.passed(checks) and params == {'lookback': 50, 'flag': True}
    spec = interface.check(interface.TEMPLATE)[1]
    spec[0]['end'] = None
    spec[0]['symbols'] = ['SPY', 'QQQ']
    new = interface.replace_literal(new, 'DATA', spec)
    assert interface.check(new)[1][0]['symbols'] == ['SPY', 'QQQ']


def test_pdf_and_docx_one_pagers_extract():
    for name in ('jedi.pdf', 'jedi.docx'):
        text, source = onepager.extract(name, (FIX / name).read_bytes())
        assert 'JEDI' in text and 'Kalshi' in text, name
        assert source['kind'] == name.split('.')[-1] and len(source['sha256']) == 64


def test_rejects_empty_and_unknown_files():
    with pytest.raises(onepager.OnePagerError):
        onepager.extract('x.pdf', b'')
    with pytest.raises(onepager.OnePagerError):
        onepager.extract('x.png', b'\x89PNG....')
    with pytest.raises(onepager.OnePagerError):
        onepager.from_text('too short')


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, json.dumps(body)

    def json(self):
        return self._body


def tool_reply(script, tid='t1'):
    return FakeResponse(200, {'content': [{'type': 'tool_use', 'id': tid, 'name': 'save_strategy', 'input': {
        'name': 'JEDI', 'summary': 's', 'thesis': 't', 'at_a_glance': {'asset_class': 'US equities'},
        'script': script, 'review': {'missing': [], 'assumptions': ['a'], 'questions': []}}}],
        'usage': {'input_tokens': 10, 'output_tokens': 20}})


class Lookup:
    """Offline stand-in for studio.symbols: every symbol pulls unless listed in bad."""
    def __init__(self, bad=(), candidates=()):
        self.bad, self.cands, self.searches, self.validations = set(bad), list(candidates), [], 0

    def search(self, source, query, limit=10):
        self.searches.append((source, query))
        return {'source': source, 'query': query, 'results': self.cands}

    def check(self, source, symbols, frequency='1d', start=None, end=None, cache=None):
        return {'source': source, 'results': [{'symbol': s, 'ok': s not in self.bad} for s in symbols]}

    def validate(self, spec, cache=None):
        self.validations += 1
        return [{'name': d['name'], 'source': d['source'], 'symbol': s, 'detail': f"{d['source']} has no market {s}",
                 'description': d.get('description', '')} for d in spec for s in d['symbols'] if s in self.bad]

    def candidates(self, problem, limit=5):
        return self.cands[:limit]


def test_agent_repairs_a_failing_script_once(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        return tool_reply('import os\n' + interface.TEMPLATE if len(calls) == 1 else interface.TEMPLATE, f't{len(calls)}')

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup())
    assert len(calls) == 2
    assert 'tool_choice' not in calls[0]
    assert {t['name'] for t in calls[0]['tools']} == {'search_symbols', 'check_symbols', 'save_strategy'}
    assert calls[1]['messages'][-1]['content'][0]['is_error'] is True
    assert interface.passed(result['checks']) and result['usage'] == {'input_tokens': 20, 'output_tokens': 40}
    assert result['model'] == agent.ANTHROPIC_MODEL and 'unresolved' not in result['review']


KALSHI_ENTRY = '''    {
        "name": "politics",
        "source": "kalshi",
        "symbols": ["KXCR-NDAA", "KXGOVTSHUTDOWN-26OCT01"],
        "fields": ["close"],
        "frequency": "1d",
        "start": "2025-01-01",
        "end": None,
        "tradable": False,
        "description": "Kalshi NDAA odds",
    },
]'''
KALSHI_SCRIPT = interface.TEMPLATE.replace('    },\n]', '    },\n' + KALSHI_ENTRY).replace(
    '    trend = close', '    odds = data["politics"]\n    trend = close')


def use(name, args, tid):
    return {'type': 'tool_use', 'id': tid, 'name': name, 'input': args}


def reply(*blocks):
    return FakeResponse(200, {'content': list(blocks), 'usage': {'input_tokens': 10, 'output_tokens': 20}})


def saved(script, tid):
    return use('save_strategy', {'name': 'JEDI', 'summary': 's', 'thesis': 't', 'at_a_glance': {}, 'script': script,
                                 'review': {'missing': [], 'assumptions': [], 'questions': []}}, tid)


def test_agent_searches_then_swaps_an_invented_symbol(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    assert interface.passed(interface.check(KALSHI_SCRIPT)[0])
    lookup = Lookup(bad={'KXCR-NDAA'}, candidates=[{'symbol': 'KXNDAA-26JUL-26DEC25', 'title': 'FY2027 NDAA law'}])
    calls = []
    turns = [
        lambda: reply(use('search_symbols', {'source': 'kalshi', 'query': 'ndaa'}, 's1')),
        lambda: reply(saved(KALSHI_SCRIPT, 'v1')),
        lambda: reply(use('fix_symbols', {'replacements': [{'old': 'KXCR-NDAA', 'new': 'KXNDAA-26JUL-26DEC25',
                                                            'note': 'NDAA odds from the FY2027 NDAA market'}]}, 'f1')),
    ]

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        return turns[len(calls) - 1]()

    result = agent.write('one pager text ' * 20, post=post, lookup=lookup)
    assert len(calls) == 3 and lookup.searches == [('kalshi', 'ndaa')]
    # The search result went back as a tool_result; the bad symbol went back with its real candidate.
    assert calls[1]['messages'][-1]['content'][0]['tool_use_id'] == 's1'
    feedback = calls[2]['messages'][-1]['content'][-1]
    assert feedback['is_error'] and 'KXCR-NDAA' in feedback['content'] and 'KXNDAA-26JUL-26DEC25' in feedback['content']
    assert any(t['name'] == 'fix_symbols' for t in calls[2]['tools'])
    assert '"KXNDAA-26JUL-26DEC25"' in result['script'] and 'KXCR-NDAA' not in result['script']
    assert result['data_spec'][1]['symbols'] == ['KXNDAA-26JUL-26DEC25', 'KXGOVTSHUTDOWN-26OCT01']
    assert 'NDAA odds from the FY2027 NDAA market' in result['review']['assumptions']
    assert 'unresolved' not in result['review'] and interface.passed(result['checks'])
    assert result['usage'] == {'input_tokens': 30, 'output_tokens': 60}


def test_agent_saves_the_draft_with_unresolved_symbols(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    lookup = Lookup(bad={'KXCR-NDAA'}, candidates=[{'symbol': 'KXNDAA-26JUL-26DEC25', 'title': 'FY2027 NDAA law',
                                                    'opened': '2026-07-09', 'closes': '2026-12-25'}])
    calls = []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        if len(calls) == 1:
            return reply(saved(KALSHI_SCRIPT, 'v1'))
        # The model keeps answering with a symbol that is not in the script.
        return reply(use('fix_symbols', {'replacements': [{'old': 'KXNOPE', 'new': 'KXNOPE2'}]}, f'f{len(calls)}'))

    result = agent.write('one pager text ' * 20, post=post, lookup=lookup)
    assert len(calls) == 1 + agent.DATA_ROUNDS + 1  # the last fix did not apply: said once more
    assert interface.passed(result['checks'])  # the draft is saved as written
    [u] = result['review']['unresolved']
    assert u['name'] == 'politics' and u['symbol'] == 'KXCR-NDAA' and u['source'] == 'kalshi'
    assert u['candidates'] == [{'symbol': 'KXNDAA-26JUL-26DEC25', 'title': 'FY2027 NDAA law',
                                'opened': '2026-07-09', 'closes': '2026-12-25'}]
    assert any(m['section'] == 'Data Requirements' and 'KXCR-NDAA' in m['detail'] for m in result['review']['missing'])


def test_agent_must_save_after_enough_searches(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        if json.get('tool_choice'):
            return reply(saved(interface.TEMPLATE, 'v'))
        return reply(use('search_symbols', {'source': 'yahoo', 'query': 'spy'}, f's{len(calls)}'))

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup())
    assert len(calls) == agent.MAX_LOOKUPS + 1
    assert calls[-1]['tool_choice'] == {'type': 'tool', 'name': 'save_strategy'}
    assert interface.passed(result['checks'])


def test_a_failed_repair_turn_keeps_the_saved_draft(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        if len(calls) == 1:
            return reply(saved(KALSHI_SCRIPT, 'v1'))
        return FakeResponse(500, {'error': 'overloaded'})

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(bad={'KXCR-NDAA'}))
    assert len(calls) == 2 and result['review']['unresolved'][0]['symbol'] == 'KXCR-NDAA'


def test_fix_symbols_only_touches_quoted_symbols():
    out = {'script': 'DATA = [{"symbols": ["AB", "ABC"]}]\nx = "AB"\ny = \'AB\'\nz = "XAB"\n', 'review': {}}
    new, errors = agent.apply_fix(out, {'replacements': [{'old': 'AB', 'new': 'QQ'}, {'old': 'ZZ', 'new': 'Y'}]})
    assert new['script'] == 'DATA = [{"symbols": ["QQ", "ABC"]}]\nx = "QQ"\ny = \'QQ\'\nz = "XAB"\n'
    assert errors == ["'ZZ' is not in the script"] and out['script'].count('"AB"') == 2
    assert new['review']['assumptions'] == ['Used QQ in place of AB, which does not exist']


def test_agent_reports_missing_credit_as_unavailable(monkeypatch):
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    monkeypatch.setenv('AI_GATEWAY_API_KEY', 'x')

    def post(url, json, timeout, headers):
        assert url == agent.GATEWAY_URL and json['model'] == 'anthropic/claude-opus-5.5'
        return FakeResponse(403, {'error': {'message': 'Free tier users do not have access to this model.'}})

    with pytest.raises(agent.AgentUnavailable):
        agent.write('x' * 200, post=post)


def test_route_uses_deepseek_when_its_key_is_set(monkeypatch):
    from studio import agent
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('AGENT_MODEL', raising=False)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'k')
    url, auth, model = agent.route()
    assert url == agent.DEEPSEEK_URL and auth == {'x-api-key': 'k'} and model == 'deepseek-chat'


def test_symbols_are_checked_while_an_advisory_check_fails(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    unused = KALSHI_SCRIPT.replace('    odds = data["politics"]\n', '')
    assert [c['id'] for c in interface.check(unused)[0] if not c['ok']] == ['data_used']
    fixed = KALSHI_SCRIPT.replace('KXCR-NDAA', 'KXNDAA-26JUL-26DEC25')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        return reply(saved(unused if len(calls) == 1 else fixed, f'v{len(calls)}'))

    result = agent.write('one pager text ' * 20, post=post,
                         lookup=Lookup(bad={'KXCR-NDAA'}, candidates=[{'symbol': 'KXNDAA-26JUL-26DEC25'}]))
    feedback = calls[1]['messages'][-1]['content'][-1]['content']
    assert 'data_used' in feedback and 'KXCR-NDAA' in feedback and 'KXNDAA-26JUL-26DEC25' in feedback
    assert len(calls) == 2 and interface.passed(result['checks']) and 'unresolved' not in result['review']


def test_an_unrepaired_advisory_check_still_reports_unresolved_symbols(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    unused = KALSHI_SCRIPT.replace('    odds = data["politics"]\n', '')
    result = agent.write('one pager text ' * 20, post=lambda url, json, timeout, headers: reply(saved(unused, 'v')),
                         lookup=Lookup(bad={'KXCR-NDAA'}))
    assert result['review']['unresolved'][0]['symbol'] == 'KXCR-NDAA'


def test_a_dry_run_crash_goes_back_for_one_repair(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    broken = interface.TEMPLATE.replace('    return trend', '    mu, sd = close.mean()\n    return trend')
    calls, runs = [], []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        return reply(saved(broken if len(calls) == 1 else interface.TEMPLATE, f'v{len(calls)}'))

    def trial(script, wall):
        runs.append(wall)
        if 'mu, sd' in script:
            return {'ok': False, 'stage': 'script', 'error': 'ValueError: too many values to unpack (expected 2)',
                    'detail': 'line 22 in positions'}
        return {'ok': True, 'metrics': {}}

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(), trial=trial)
    feedback = calls[1]['messages'][-1]['content'][-1]['content']
    assert 'dry run' in feedback and 'too many values to unpack' in feedback and 'line 22' in feedback
    assert len(calls) == 2 and len(runs) == 2 and all(w <= agent.TRIAL_WALL_S for w in runs)
    assert 'mu, sd' not in result['script'] and result['review']['trial']['ok'] is True


def test_dry_run_trouble_never_costs_the_draft(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(1)
        return reply(saved(interface.TEMPLATE, f'v{len(calls)}'))

    def no_sandbox(script, wall):
        raise RuntimeError('no OIDC token')
    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(), trial=no_sandbox)
    assert len(calls) == 1 and interface.passed(result['checks']) and result['review']['trial']['stage'] == 'sandbox'

    def slow(script, wall):  # a run that hits the dry run's short limit is not sent back as a bug
        return {'ok': False, 'stage': 'limits', 'error': 'The script ran longer than 60 seconds'}
    calls.clear()
    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(), trial=slow)
    assert len(calls) == 1 and result['review']['trial']['stage'] == 'limits'


def test_a_dry_run_crash_is_fixed_with_a_snippet_edit(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    broken = interface.TEMPLATE.replace('    return trend', '    mu, sd = close.mean()\n    return trend')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        if len(calls) == 1:
            return reply(saved(broken, 'v1'))
        if len(calls) == 2:  # a snippet that is not in the script is sent back once
            return reply(use('edit_script', {'edits': [{'old': 'mu, sd = close.std()', 'new': ''}]}, 'e1'))
        return reply(use('edit_script', {'edits': [{'old': '    mu, sd = close.mean()\n', 'new': ''}]}, 'e2'))

    def trial(script, wall):
        return {'ok': False, 'stage': 'script', 'error': 'ValueError'} if 'mu, sd' in script else {'ok': True}

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(), trial=trial)
    assert any(t['name'] == 'edit_script' for t in calls[1]['tools'])
    assert 'not found' in calls[2]['messages'][-1]['content'][-1]['content']
    assert len(calls) == 3 and result['script'] == interface.TEMPLATE and result['review']['trial']['ok'] is True


def test_a_reply_without_its_script_never_replaces_the_draft(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        if len(calls) == 1:  # cut off at the output cap
            return reply(use('save_strategy', {'name': 'JEDI', 'summary': 's'}, 'c1'))
        if len(calls) == 2:
            return reply(saved(KALSHI_SCRIPT, 'v2'))
        return reply(use('save_strategy', {'name': 'JEDI v3', 'summary': 'better'}, f'c{len(calls)}'))

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(bad={'KXCR-NDAA'}))
    assert 'without a script' in calls[1]['messages'][-1]['content'][-1]['content']
    assert result['script'] == KALSHI_SCRIPT and result['name'] == 'JEDI v3'


def test_a_late_error_keeps_the_saved_draft(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')

    class Broken(Lookup):
        def validate(self, spec, cache=None):
            raise RuntimeError('Kalshi is down')
    result = agent.write('one pager text ' * 20, lookup=Broken(),
                         post=lambda url, json, timeout, headers: reply(saved(interface.TEMPLATE, 'v')))
    assert result['script'] == interface.TEMPLATE and interface.passed(result['checks'])


def test_an_edit_that_breaks_the_script_falls_back_to_the_last_runnable_one(monkeypatch, capsys):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    broken = interface.TEMPLATE.replace('    return trend', '    mu, sd = close.mean()\n    return trend')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(1)
        if len(calls) == 1:
            return reply(saved(broken, 'v1'))
        # Every "fix" turns DATA into an expression, which no repair undoes.
        return reply(use('edit_script', {'edits': [{'old': 'DATA = [', 'new': 'DATA = list() + ['}]}, f'e{len(calls)}'))

    def trial(script, wall):
        return {'ok': False, 'stage': 'script', 'error': 'ValueError'}

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(), trial=trial)
    assert result['script'] == broken and agent.runnable(result['checks'])
    log = capsys.readouterr().out
    assert log.startswith('agent-trace') and 'last runnable version' in log


def test_a_dry_run_that_never_trades_goes_back_once(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    calls = []

    def post(url, json, timeout, headers):
        calls.append(copy.deepcopy(json))
        if len(calls) == 1:
            return reply(saved(interface.TEMPLATE.replace('"lookback": 200', '"lookback": 9000'), 'v1'))
        return reply(use('edit_script', {'edits': [{'old': '"lookback": 9000', 'new': '"lookback": 200'}]}, 'e1'))

    def trial(script, wall):
        flat = '9000' in script
        return {'ok': True, 'metrics': {'bars': 569, 'trades': 0 if flat else 12, 'exposure': 0.0 if flat else 0.6}}

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(), trial=trial)
    assert 'never held a position in 569 bars' in calls[1]['messages'][-1]['content'][-1]['content']
    assert len(calls) == 2 and result['review']['trial']['trades'] == 12 and '"lookback": 200' in result['script']


def test_a_repair_that_makes_the_dry_run_worse_is_dropped(monkeypatch):
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'test')
    calls, seen = [], []

    def post(url, json, timeout, headers):
        calls.append(1)
        if len(calls) == 1:
            return reply(saved(interface.TEMPLATE, 'v1'))
        n = len(calls)  # each "fix" adds a line that crashes
        return reply(use('edit_script', {'edits': [{'old': '    return trend', 'new': f'    x{n} = params["missing"]\n    return trend'}]}, f'e{n}'))

    def trial(script, wall):
        seen.append(script)
        if 'params["missing"]' in script:
            return {'ok': False, 'stage': 'script', 'error': "KeyError: 'missing'"}
        return {'ok': True, 'metrics': {'bars': 500, 'trades': 0, 'exposure': 0.0}}

    result = agent.write('one pager text ' * 20, post=post, lookup=Lookup(), trial=trial)
    assert len(calls) == 1 + agent.RUN_REPAIRS and len(seen) == agent.RUN_REPAIRS + 1
    assert result['script'] == interface.TEMPLATE and result['review']['trial']['ok'] is True
    assert agent.grade({'ok': True, 'metrics': {'trades': 3}}) == 2 and agent.grade(None) == 0
