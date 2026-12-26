"""JATS helpers: title/abstract, discussion paragraphs, and coordinate rows (tables + in-text)."""
import re
from lxml import etree
MINUS = str.maketrans({'−':'-','–':'-','—':'-','‐':'-','‑':'-','‒':'-','﹣':'-','－':'-','∶':':','：':':','\xa0':' ','\u2009':' ','\u2005':' ','\u200a':' ','\u2002':' ','\u2003':' ','\u202f':' '})
def ln(e): return etree.QName(e).localname if isinstance(e.tag, str) else ''
def text(e, skip=('table-wrap','fig','disp-formula','fn')):
    out = []
    def rec(n, top=False):
        if not isinstance(n.tag, str): out.append(n.tail or ''); return
        t = ln(n)
        if not top and t in skip: out.append(' '+(n.tail or '')); return
        if t == 'xref' and n.get('ref-type') == 'bibr':
            s = ''.join(n.itertext())
            out.append(f'[{s}]' if re.fullmatch(r'[\d,\-– ]+', s or '') else s)
        else:
            out.append(n.text or '')
            for c in n: rec(c)
        if not top: out.append(n.tail or '')
    rec(e, True)
    return re.sub(r'\s+', ' ', ''.join(out).translate(MINUS)).strip()
NUM = r'[+-]?\s?\d{1,3}(?:\.\d+)?'
TRI = re.compile(rf'(?<![\d.])[\[(]?\s*({NUM})\s*[,;:/ |]\s*({NUM})\s*[,;:/ |]\s*({NUM})\s*[\])]?(?![\d.])')
XYZ = re.compile(rf'x\s*[=:,]?\s*({NUM})\s*[,;]?\s*(?:and\s*)?y\s*[=:]\s*({NUM})\s*[,;]?\s*(?:and\s*)?z\s*[=:]\s*({NUM})', re.I)
XYZ2 = re.compile(rf'(?:x\s*,\s*y\s*,\s*z|xyz)\s*[=:]?\s*[\[(]?\s*({NUM})\s*[,;/ ]\s*({NUM})\s*[,;/ ]\s*({NUM})', re.I)
PAREN = re.compile(rf'[\[(]\s*({NUM})\s*[,;/]\s*({NUM})\s*[,;/]\s*({NUM})\s*[\])]')
def fnum(s): return float(s.replace(' ', '').replace('+', ''))
def ok(x, y, z): return abs(x) <= 78 and -112 <= y <= 80 and -72 <= z <= 88 and not (x == y == z == 0)
def grid(tab):
    """expand rowspan/colspan -> list of rows of strings, header row count"""
    rows, nhead, carry = [], 0, {}
    for tr in tab.iter('{*}tr', 'tr'):
        inhead = any(ln(a) == 'thead' for a in tr.iterancestors())
        row, c = [], 0; cells = [k for k in tr if ln(k) in ('td','th')]; it = iter(cells); r = len(rows)
        while True:
            while (r, c) in carry: row.append(carry.pop((r, c))); c += 1
            try: k = next(it)
            except StopIteration: break
            s = text(k, skip=()); cs = int(re.sub(r'\D','',k.get('colspan') or '1') or 1); rs = int(re.sub(r'\D','',k.get('rowspan') or '1') or 1)
            for j in range(min(cs, 60)):
                row.append(s if j == 0 else s)
                for q in range(1, min(rs, 200)): carry[(r+q, c)] = s
                c += 1
        while (r, c) in carry: row.append(carry.pop((r, c))); c += 1
        rows.append(row); nhead += inhead
    return rows, nhead
def isnum(s): return re.fullmatch(NUM, s.strip()) is not None
def table_peaks(tw, tid):
    out = []; cap = ' '.join(text(c, skip=()) for c in tw if ln(c) in ('label','caption'))
    for tab in tw.iter('{*}table', 'table'):
        rows, nh = grid(tab)
        if not rows: continue
        hdr = rows[:max(nh, 1)]; blocks = []
        # x / y / z column triplets from any header-like row
        for r in rows[:max(nh, 1)+2]:
            low = [re.sub(r'[^a-z]', '', re.sub(r'\(.*?\)|mm|mni|tal(airach)?|coord\w*', '', c.lower())) for c in r]
            b = [i for i in range(len(low)-2) if low[i] == 'x' and low[i+1] == 'y' and low[i+2] == 'z']
            if b: blocks = b; break
        ctx = ''
        for ri, r in enumerate(rows):
            if ri < nh: continue
            uniq = [c for c in dict.fromkeys(r) if c]
            hits = []
            for b in blocks:
                if b+2 < len(r) and all(isnum(r[b+j]) for j in range(3)):
                    hits.append(([fnum(r[b+j]) for j in range(3)], ' | '.join(r[b:b+3])))
            if not blocks:
                h = ' '.join(' '.join(x) for x in hdr).lower() + ' ' + cap.lower()
                coordish = re.search(r'mni|talairach|coord|peak|x\W{0,3}y\W{0,3}z', h)
                for i, c in enumerate(r):
                    m = TRI.fullmatch(c.strip()) or XYZ.search(c)
                    if m and (i == 0 or r[i-1] != c) and (coordish or '-' in c): hits.append(([fnum(g) for g in m.groups()], c))
                if not hits:   # three consecutive bare integers with headers mentioning coordinates
                    if re.search(r'mni|talairach|coordinat|x\W{0,3}y\W{0,3}z', h):
                        for i in range(len(r)-2):
                            t = r[i:i+3]
                            if all(re.fullmatch(r'[+-]?\s?\d{1,3}(\.\d{1,2})?', c.strip()) for c in t):
                                v = [fnum(c) for c in t]
                                if ok(*v) and (min(v) < 0): hits.append((v, ' | '.join(t))); break
            if not hits:
                if len(uniq) == 1 and len(uniq[0]) < 200: ctx = uniq[0]
                continue
            lab = [c for c in uniq if re.search(r'[A-Za-z]{2,}', c) and not isnum(c)][:4]
            for v, cell in hits:
                if ok(*v): out.append(dict(src=tid, row=ri, ctx=ctx[:100], label=' ; '.join(lab)[:140], xyz=v, cell=cell[:60]))
    return out, cap
def parse_article(xml):
    root = etree.fromstring(xml, etree.XMLParser(recover=True, huge_tree=True))
    art = root if ln(root) == 'article' else next(root.iter('{*}article', 'article'), None)
    if art is None: return dict(article_type='NOT-ARTICLE')
    f = lambda t: next(art.iter('{*}'+t, t), None)
    title = text(f('article-title')) if f('article-title') is not None else ''
    absn = [a for a in art.iter('{*}abstract','abstract') if a.get('abstract-type') in (None, 'section', 'sections')]
    abstract = text(absn[0]) if absn else ''
    body = f('body'); disc, paras = [], []; res_disc = False
    if body is not None:
        secs = [s for s in body if ln(s) == 'sec']
        def head(s):
            t = next((c for c in s if ln(c) == 'title'), None); return text(t).lower() if t is not None else ''
        def ps(s): return [text(p) for p in s.iter('{*}p','p') if not any(ln(a) in ('table-wrap','fig','fn','caption') for a in p.iterancestors())]
        for s in secs:
            h = head(s) + ' ' + (s.get('sec-type') or '').lower()
            if re.search(r'discussion|conclusion|concluding|general remarks', h): disc += ps(s)
        paras = ps(body)
    peaks, caps = [], {}
    scope = body if body is not None else art
    alltw = list(art.iter('{*}table-wrap','table-wrap'))
    for i, tw in enumerate(alltw, 1):
        p, cap = table_peaks(tw, f'T{i}')
        if p: peaks += p; caps[f'T{i}'] = cap[:300]
    for pi, p in enumerate(paras):
        for rx in (XYZ, XYZ2, PAREN):
            for m in rx.finditer(p):
                v = [fnum(g) for g in m.groups()]
                if ok(*v) and any(abs(a) >= 10 for a in v) and (min(v) < 0 or rx is not PAREN):
                    k = dict(src='text', row=pi, ctx='', label=p[max(0, m.start()-90):m.start()].strip(), xyz=v, cell=m.group(0)[:60])
                    if not any(q['src'] == 'text' and q['xyz'] == v for q in peaks): peaks.append(k)
    full = ' '.join(paras) + ' ' + ' '.join(caps.values())
    mni = len(re.findall(r'\bMNI\b|Montreal Neurological', full)); tal = len(re.findall(r'Talairach', full))
    capmni = sum(len(re.findall(r'\bMNI\b|Montreal', c)) for c in caps.values()); captal = sum(len(re.findall(r'Talairach', c)) for c in caps.values())
    space = 'MNI' if capmni > captal else 'TAL' if captal > capmni else ('MNI' if mni >= tal and mni else 'TAL' if tal else 'UNKNOWN')
    lic = f('license'); 
    return dict(article_type=art.get('article-type'), title=title, abstract=abstract, discussion=disc, peaks=peaks, captions=caps,
                space=space, n_mni=mni, n_tal=tal, license=(text(lic)[:160] if lic is not None else None), n_paras=len(paras))
