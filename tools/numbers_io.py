#!/usr/bin/env python3
r"""Read/write the single user-facing numbers file (manuscript/numbers.tex).

Format, one key per line (comments after % are kept):
  \defres{key}{}                 % [Table 4] ... expected 0.82 (0.80-0.84)     <- unfilled
  \defres{key}{0.823}            % [Table 4] ... measured 2026-11-08 by run_x.py <- filled
Series for curves use comma lists: \defres{fig5_bsu_trivia}{0.81,0.82,0.83}

CLI:
  numbers.py get  FILE key
  numbers.py set  FILE key value [--note "measured ..."]
  numbers.py missing FILE            # list unfilled keys
  numbers.py clear-measured FILE     # empty all values whose comment says 'measured'
Python: from numbers_io import load, set_value  (see functions below)
"""
import re, sys
from pathlib import Path

LINE = re.compile(r'^(\s*\\defres\{([^}]*)\}\{)([^}]*)(\}.*)$')


def load(path):
    vals = {}
    for line in Path(path).read_text(encoding='utf8').splitlines():
        m = LINE.match(line)
        if m:
            vals[m.group(2)] = m.group(3).strip()
    return vals


def set_value(path, key, value, note=None):
    if not key.startswith('fig'):
        value = re.sub(r'(?<![\w$])-(?=\d)', '$-$', str(value))
    p = Path(path); lines = p.read_text(encoding='utf8').splitlines(); done = False
    for i, line in enumerate(lines):
        m = LINE.match(line)
        if m and m.group(2) == key:
            rest = m.group(4)
            if note:
                comment = rest.split('%', 1)[1].strip() if '%' in rest else ''
                comment = re.split(r'\s*\|\s*(?:measured|derived|reported)', comment)[0].strip()
                rest = '}  % ' + (comment + ' | ' if comment else '') + note
            lines[i] = m.group(1) + str(value) + rest
            done = True
            break
    if not done:
        lines.append('\\defres{%s}{%s}%s' % (key, value, ('  % ' + note) if note else ''))
    p.write_text('\n'.join(lines) + '\n', encoding='utf8')


def as_float(v):
    try:
        return float(str(v).replace('\\%', '').replace('%', '').replace('+', '').replace('$', '').replace('\\,', '').replace(',', ''))
    except ValueError:
        return None


def as_list(v):
    if v is None or str(v).strip() == '':
        return None
    try:
        return [float(x) for x in str(v).split(',')]
    except ValueError:
        return None


if __name__ == '__main__':
    cmd, f = sys.argv[1], sys.argv[2]
    if cmd == 'get':
        print(load(f).get(sys.argv[3], ''))
    elif cmd == 'set':
        note = sys.argv[sys.argv.index('--note') + 1] if '--note' in sys.argv else None
        set_value(f, sys.argv[3], sys.argv[4], note)
    elif cmd == 'clear-measured':      # empty every value whose comment says it was measured (keeps derived/reported)
        lines = Path(f).read_text(encoding='utf8').splitlines(); n = 0
        for i, line in enumerate(lines):
            m = LINE.match(line)
            if m and m.group(3).strip() and 'measured' in m.group(4).lower():
                lines[i] = m.group(1) + m.group(4); n += 1
        Path(f).write_text('\n'.join(lines) + '\n', encoding='utf8'); print('cleared', n, 'measured values')
    elif cmd == 'missing':
        for k, v in load(f).items():
            if v == '':
                print(k)
