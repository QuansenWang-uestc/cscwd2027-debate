"""GPU time held in the v2 round (REDESIGN 2026-11-23 cap: 3 h = 10800 s), from logs/gpu_v2.log.
Sums held_s of FREE and ACCOUNT lines; a LOCK without a matching FREE/ACCOUNT is counted up to now (conservative).
Prints: used_s remaining_s open_labels"""
import re, sys, time, datetime
CAP = 10800
LOG = sys.argv[1] if len(sys.argv) > 1 else '/home/zyc/auto/research/2026-11-19_cscwd27_debate/logs/gpu_v2.log'
used, open_ = 0, {}
for l in open(LOG):
    m = re.match(r'\[(\S+ \S+)\] (LOCK|FREE|ACCOUNT|NOTE) (\S+)', l)
    if not m:
        continue
    t = datetime.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S').timestamp(); kind, lab = m.group(2), m.group(3)
    if kind == 'LOCK':
        open_.setdefault(lab, []).append(t)
    elif kind in ('FREE', 'ACCOUNT'):
        h = re.search(r'held_s=(\d+)', l)
        used += int(h.group(1)) if h else 0
        if open_.get(lab):
            open_[lab].pop(0)
now = time.time()
for lab, ts in open_.items():
    for t in ts:
        used += now - t
print(int(used), int(CAP - used), ','.join(l for l, ts in open_.items() if ts) or '-')
