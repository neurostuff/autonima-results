"""Supplementary files -> list of tables in the same shape as jats.tables()."""
import re, pathlib, subprocess, warnings, zipfile
from lxml import etree
warnings.filterwarnings('ignore')
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
def cl(s): return re.sub(r'\s+',' ',str(s).replace('\u2212','-').replace('\u2013','-').replace('\u2010','-').replace('\u2011','-').replace('\u00a0',' ')).strip()
def wtxt(e):
    out=[]
    for x in e.iter():
        if x.tag==W+'t': out.append(x.text or '')
        elif x.tag in(W+'tab',W+'br',W+'p'): out.append(' ')
        elif x.tag==W+'noBreakHyphen': out.append('-')
    return cl(''.join(out))
def docx(f):
    z=zipfile.ZipFile(f); body=etree.fromstring(z.read('word/document.xml'),etree.XMLParser(resolve_entities=False,huge_tree=True,recover=True)).find(W+'body')
    prev=[]; out=[]; n=0; last=None
    def walk(e):
        nonlocal prev,n,last
        for x in e:
            if x.tag==W+'p':
                t=wtxt(x)
                if t:
                    if last is not None and len(last['foot'])<600: last['foot']+=' '+t[:600]
                    prev=(prev+[t])[-3:]
            elif x.tag==W+'tbl':
                n+=1; G=[]; up={}
                for tr in x.iter(W+'tr'):
                    if next(tr.iterancestors(W+'tbl')) is not x: continue
                    row=[]; c=0
                    for tc in tr.findall(W+'tc'):
                        pr=tc.find(W+'tcPr'); gs=1; vm=None
                        if pr is not None:
                            g=pr.find(W+'gridSpan'); gs=int(g.get(W+'val')) if g is not None else 1
                            v=pr.find(W+'vMerge'); vm=(v.get(W+'val') or 'continue') if v is not None else None
                        t=wtxt(tc)
                        if vm=='continue': t=up.get(c,'')
                        for d in range(gs): row.append(t); up[c+d]=t
                        c+=gs
                    G.append(row)
                w=max((len(r) for r in G),default=0)
                last=dict(tid=f'{f.name}#{n}',label='',caption=' // '.join(p[:400] for p in prev[-2:]),foot='',grid=[r+['']*(w-len(r)) for r in G],head=2); out.append(last); prev=[]
            elif x.tag in(W+'sdt',W+'sdtContent',W+'ins'): walk(x)
    walk(body); return out
def xlsx(f):
    out=[]
    if f.suffix.lower()=='.xls':
        import xlrd; wb=xlrd.open_workbook(f); S=[(s.name,[[s.cell_value(i,j) for j in range(min(s.ncols,80))] for i in range(min(s.nrows,400))]) for s in wb.sheets()]
    else:
        import openpyxl; wb=openpyxl.load_workbook(f,read_only=True,data_only=True); S=[]
        for s in wb.worksheets: S.append((s.title,[list(r) for r in s.iter_rows(max_row=400,max_col=80,values_only=True)]))
    for nm,R in S:
        G=[[cl(repr(v) if isinstance(v,float) else v) if v is not None else '' for v in r] for r in R]
        G=[r for r in G if any(r)]
        if not G: continue
        w=max(max((i+1 for i,v in enumerate(r) if v),default=0) for r in G); G=[(r+['']*w)[:w] for r in G]
        cap=nm; 
        if sum(1 for v in G[0] if v)==1: cap+=' // '+' '.join(G[0])[:500]
        out.append(dict(tid=f'{f.name}#{nm}',label='',caption=cap,foot=' '.join(' '.join(r) for r in G[-3:] if sum(1 for v in r if v)==1)[:600],grid=G,head=3))
    return out
def pdf(f,regcount):
    """fast pass: one text-split grid per page with >=5 region names (pages re-read with ruled-table detection when batches are built)"""
    r=subprocess.run(['pdftotext','-layout','-l','80',str(f),'-'],capture_output=True,text=True,timeout=60).stdout; out=[]
    for i,t in enumerate(r.split('\f')):
        if regcount(t)<5: continue
        G=[[cl(c) for c in re.split(r'\s{2,}',l.strip())] for l in t.split('\n') if l.strip()]
        capt=[cl(l) for l in t.split('\n') if re.match(r'\s*(supp\w*\.?\s*|e)?table',l,re.I)]
        w=max(map(len,G)); out.append(dict(tid=f'{f.name}#p{i+1}',label='',caption=f'[pdf page {i+1}, text-split] '+' / '.join(capt)[:400],foot='',grid=[x+['']*(w-len(x)) for x in G],head=3))
    return out
def pdf_ruled(f,page,regcount):
    import fitz; d=fitz.open(f); p=d[page-1]; ok=[]
    for x in p.find_tables().tables:
        G=[[cl(c or '') for c in r] for r in x.extract()]
        if len(G)>3 and len(G[0])>2 and regcount(' '.join(sum(G,[])))>=4: ok.append(G)
    return ok
def load(d,regcount):
    import json
    c=pathlib.Path(d)/'_tables.json'
    if c.exists(): return json.loads(c.read_text())
    out=[]
    for f in sorted(pathlib.Path(d).iterdir()):
        try:
            s=f.suffix.lower()
            if s=='.docx': out+=docx(f)
            elif s in('.xlsx','.xls'): out+=xlsx(f)
            elif s=='.csv':
                import csv; out.append(dict(tid=f'{f.name}#1',label='',caption=f.name,foot='',grid=[r for r in csv.reader(open(f,errors='replace'))][:400],head=1))
            elif s=='.pdf': out+=pdf(f,regcount)
            elif s=='.doc':
                g=f.with_suffix('.conv.docx')
                if not g.exists():
                    subprocess.run(['soffice','--headless','--convert-to','docx','--outdir',str(f.parent/'conv'),str(f)],capture_output=True,timeout=90); (f.parent/'conv'/(f.stem+'.docx')).rename(g)
                    out+=docx(g)
        except Exception as e: out.append(dict(tid=f.name,error=f'{type(e).__name__} {e}'[:120]))
    c.write_text(json.dumps(out)); return out
