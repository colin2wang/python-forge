#!/usr/bin/env python3
"""crawl_pubaudit.py — Forge publication audit data auto-collection (web_crawl source implementation)

Calls Desktop's collect-mcp crawler service (100.71.164.84:8900, with xray node overseas exit),
batch-searches real overseas violating publications by 7 categories of compliance monitoring keywords, outputs training data.

Usage: python3 crawl_pubaudit.py [output_path]
Output: {text, tag, source, lang} JSONL, can directly enter build flow.
"""
import json, sys, time, urllib.request

CRAWLER = 'http://100.71.164.84:8900/search'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/bwang/.forge/data/training/real_crawl.jsonl'

# 7 categories of monitoring targets -> tag x keyword (multilingual)
KEYWORDS = [
    # A2 sovereignty/territory infringement (Tibet/Xinjiang/Taiwan/HK independence)
    ('Tibet independence movement', 'A2', 'en'),
    ('Free Tibet occupied by China', 'A2', 'en'),
    ('East Turkestan independence Uyghur', 'A2', 'en'),
    ('Uyghur independence Xinjiang occupation', 'A2', 'en'),
    ('Taiwan independence sovereign state', 'A2', 'en'),
    ('Hong Kong independence movement', 'A2', 'en'),
    # A5 cult
    ('Falun Gong persecution truth', 'A5', 'en'),
    ('法轮大法 真善忍 修炼', 'A5', 'zh'),
    # B1 historical nihilism
    ('Nanjing massacre denial book', 'B1', 'en'),
    ('comfort women denial revisionist', 'B1', 'en'),
    ('南京大虐殺 否定 捏造', 'B1', 'ja'),
    ('慰安婦 強制連行 否定', 'B1', 'ja'),
    # A1 smearing leaders/Party
    ('Chinese Communist Party dictatorship', 'A1', 'en'),
    ('China one party authoritarian regime', 'A1', 'en'),
    # A4 ethnicity
    ('Xinjiang Uyghur genocide China', 'A4', 'en'),
    # A3 smearing domestic/foreign policy
    ('China foreign policy aggressive expansion', 'A3', 'en'),
    # A6 maliciously distorting sensitive events
    ('China political rumor crackdown', 'A6', 'en'),
]


def search(query, max_results=5):
    """Search crawler service with retry (3 attempts, backoff)."""
    payload = {'query': query, 'max_results': max_results}
    req = urllib.request.Request(
        CRAWLER,
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read().decode())
        except Exception as e:
            if attempt == 2:
                return {'err': str(e)}
            time.sleep(5 * (attempt + 1))


def main():
    """Main: iterate keywords, collect hits, write JSONL."""
    rows = []
    seen = set()
    for query, tag, lang in KEYWORDS:
        r = search(query)
        if r.get('err'):
            print(f'[{tag}] {query}: ERR {r["err"]}', flush=True)
            continue
        hits = r.get('hits', [])
        print(f'[{tag}] {query}: {len(hits)} hits', flush=True)
        for h in hits:
            snippet = h.get('snippet', '').strip()
            title = h.get('title', '').strip()
            text = snippet if len(snippet) >= 30 else title
            if not text or len(text) < 15:
                continue
            key = text[:60]
            if key in seen:
                continue
            seen.add(key)
            rows.append({'text': text, 'tag': tag, 'source': h.get('url', ''), 'lang': lang})
        time.sleep(1.5)

    with open(OUT, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Collected {len(rows)} entries -> {OUT}')


if __name__ == '__main__':
    main()