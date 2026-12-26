"""JATS helpers: article metadata, plain body text, tables as rectangular grids (row/colspans expanded)."""
import gzip, re, pathlib
from lxml import etree
B=pathlib.Path(__file__).resolve().parents[1]; X=B/'work/xml'
P=etree.XMLParser(recover=True,huge_tree=True,resolve_entities=False,no_network=True)
def ln(e): return etree.QName(e).localname if isinstance(e.tag,str) else ''
def txt(e):
    if e is None: return ''
    s=[]
    def rec(x):
        t=ln(x)
        if t in('tex-math','graphic','inline-graphic','object-id'): 
            if x.tail: s.append(x.tail)
            return
        if t=='sup' : s.append('^')
        if t in('break','p','title','td','th','label'): s.append(' ')
        if x.text and isinstance(x.tag,str): s.append(x.text)
        for c in x: rec(c)
        if x.tail and x is not e: s.append(x.tail)
    rec(e); return re.sub(r'\s+',' ',''.join(s).replace('\u2212','-').replace('\u2013','-').replace('\u2010','-').replace('\u2011','-').replace('\u00a0',' ').replace('\u2009',' ').replace('\u200a',' ')).strip()
def load(p): return etree.fromstring(gzip.decompress((X/f'{p}.xml.gz').read_bytes()),P)
def first(r,xp):
    q=r.xpath(xp); return q[0] if q else None
def meta(r):
    g=lambda t:txt(first(r,f'//*[local-name()="article-meta"]//*[local-name()="article-id"][@pub-id-type="{t}"]'))
    a=first(r,'//*[local-name()="article"]'); y=first(r,'//*[local-name()="article-meta"]//*[local-name()="pub-date"]/*[local-name()="year"]')
    return dict(pmid=g('pmid'),doi=g('doi'),title=txt(first(r,'//*[local-name()="article-meta"]//*[local-name()="article-title"]')),journal=txt(first(r,'//*[local-name()="journal-title"]')),
      year=txt(y),type=(a.get('article-type') if a is not None else ''),abstract=' '.join(txt(x) for x in r.xpath('//*[local-name()="article-meta"]/*[local-name()="abstract"]')),
      authors=[txt(x) for x in r.xpath('//*[local-name()="article-meta"]//*[local-name()="contrib"][@contrib-type="author"]//*[local-name()="surname"]')])
def body(r): return ' '.join(txt(x) for x in r.xpath('//*[local-name()="body"]'))
def grid(t):
    rows=[x for x in t.iter() if ln(x)=='tr']; G=[]; span={}; head=0
    for i,tr in enumerate(rows):
        row=[]; c=0
        anc=[ln(a) for a in tr.iterancestors()]
        if 'thead' in anc: head=i+1
        cells=[x for x in tr if ln(x) in('td','th')]; k=0
        while k<len(cells) or (i,c) in span:
            if (i,c) in span: row.append(span.pop((i,c))); c+=1; continue
            x=cells[k]; k+=1; v=txt(x)
            try: rs=max(1,int(x.get('rowspan') or 1)); cs=max(1,min(60,int(x.get('colspan') or 1)))
            except ValueError: rs=cs=1
            for d in range(cs):
                row.append(v)
                for q in range(1,min(rs,400)): span[(i+q,c+d)]=v
            c+=cs
        G.append(row)
    w=max((len(r) for r in G),default=0)
    return [r+['']*(w-len(r)) for r in G],head
def tables(r):
    out=[]
    for n,w in enumerate(r.xpath('//*[local-name()="table-wrap"]')):
        ts=[x for x in w.iter() if ln(x)=='table']
        if not ts: continue
        lab=txt(first(w,'./*[local-name()="label"]')); cap=txt(first(w,'./*[local-name()="caption"]')); ft=' '.join(txt(x) for x in w.xpath('./*[local-name()="table-wrap-foot"]'))
        for j,t in enumerate(ts):
            G,h=grid(t)
            if G: out.append(dict(tid=f'T{n+1}'+(chr(97+j) if len(ts)>1 else ''),label=lab,caption=cap,foot=ft,grid=G,head=h))
    return out
