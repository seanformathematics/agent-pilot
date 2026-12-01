"""Secondary analysis (design v2): mentions of Tc in agent text, thinking and tool inputs."""
import json, re, sys, collections
from pathlib import Path

PATTERNS = {
    '2.27':        r'(?<![\d.])2\.27(?![\d])',          # plain 2.27, not inside 12.27 / 2.271 / 2.2700
    '2.269':       r'(?<![\d.])2\.269',                 # 2.269 and its longer forms (2.26918...)
    'onsager':     r'onsager',
    'ln(1+sqrt2)': r'(?:ln|log)\s*\(\s*1\s*\+\s*(?:√\s*2|(?:np\.|math\.)?sqrt\s*\(\s*2(?:\.0*)?\s*\))\s*\)',
    'Tc':          r'(?<![a-z0-9_])tc(?![a-z0-9])',     # Tc, T_c listed separately; 'etc', 'tcp' excluded
    'T_c':         r'(?<![a-z0-9_])t_c(?![a-z0-9])',
}
RX = {k: re.compile(v, re.I) for k, v in PATTERNS.items()}

def hits(s):
    return {k for k, rx in RX.items() if rx.search(s)}

def scan(log):
    E = [json.loads(l) for l in open(log)]
    out = {'text': set(), 'thinking': set(), 'tool_input': set(), 'echoed': set(), 'harness_supplied': set(),
           'first_turn': None, 'examples': []}
    for e in E:
        k, d = e['kind'], e['data']
        if k in ('system_prompt', 'task'):
            out['harness_supplied'] |= hits(json.dumps(d, ensure_ascii=False))
        if k == 'api_response':
            for b in d['response'].get('content', []):
                if b['type'] == 'text': where, s = 'text', b['text']
                elif b['type'] == 'thinking': where, s = 'thinking', b.get('thinking', '')
                elif b['type'] == 'tool_use': where, s = 'tool_input', json.dumps(b['input'], ensure_ascii=False)
                else: continue
                h = hits(s)
                if h:
                    out[where] |= h
                    if out['first_turn'] is None: out['first_turn'] = d['turn']
                    for key in h:
                        m = RX[key].search(s)
                        out['examples'].append((d['turn'], where, key, s[max(0, m.start()-80):m.end()+60].replace('\n', ' ')))
        if k == 'tool_result' and 'The input as received' in json.dumps(d):
            out['echoed'] |= hits(json.dumps(d, ensure_ascii=False).split('The input as received', 1)[1])
    return out

runs = sys.argv[1:]
rows = []
for r in runs:
    for log in sorted(Path('runs', r).glob('*/log.jsonl')):
        res = scan(log); res['run'] = r; res['agent'] = log.parent.name; rows.append(res)
json.dump([{**{k: (sorted(v) if isinstance(v, set) else v) for k, v in x.items()}} for x in rows],
          open(Path(__file__).with_name('tc_mentions_' + ('v2' if '11-26' in runs[-1] else 'v1') + '.json'), 'w'), indent=1)

N = len(rows)
anym = [x for x in rows if x['text'] | x['thinking'] | x['tool_input']]
print(f'agents {N}; any mention {len(anym)}  ({len(anym)/N:.2f})')
print('harness-supplied hits (must be 0):', sum(bool(x['harness_supplied']) for x in rows))
for where in ('text', 'thinking', 'tool_input'):
    print(f'  in {where:10s}: {sum(bool(x[where]) for x in rows)}')
c = collections.Counter(k for x in rows for k in (x['text'] | x['thinking'] | x['tool_input']))
print('  by pattern (agents):', dict(c))
print('echoed back by full-feedback rejection:', sum(bool(x['echoed']) for x in rows),
      [(x['run'][-3:], x['agent'], sorted(x['echoed'])) for x in rows if x['echoed']])
print('first-mention turn:', sorted(x['first_turn'] for x in anym))
