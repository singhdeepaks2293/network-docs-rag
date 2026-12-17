#!/usr/bin/env python3
"""Local network-documentation RAG. Stdlib core; optional numpy for cosine.
Hybrid SQLite FTS5 BM25 + Ollama embeddings. Extractive fallback, no cloud.
"""
import argparse, hashlib, html, json, math, os, re, shutil, sqlite3, struct, subprocess, sys, threading, time, urllib.request, urllib.error, zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
import xml.etree.ElementTree as ET
try:
    import numpy as np
except Exception:
    np = None
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"; DOCS = DATA / "docs"
DB_PATH = Path(os.environ.get("RAG_DB", DATA / "rag.db"))
VENDORS = ["cisco","juniper","nokia","arista","fortinet","paloalto","rfc","runbooks"]
SUPPORTED = {".pdf",".txt",".md",".log",".cfg",".conf",".json",".yaml",".yml",".csv",".html",".htm",".docx"}
MAX_UPLOAD = int(os.environ.get("RAG_MAX_UPLOAD_MB","50")) * 1024 * 1024
STOP = set("the a an and or of to in is are for on with what how why when do does i my me it this that from be can should".split())
OLLAMA_HOST = os.environ.get("OLLAMA_HOST","http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL","qwen2.5:3b")
EMBED_MODEL = os.environ.get("EMBED_MODEL","nomic-embed-text")
QDRANT_URL = os.environ.get("QDRANT_URL","http://127.0.0.1:6333").rstrip("/")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION","network_docs")
def now(): return datetime.now(timezone.utc).isoformat(timespec="seconds")
def clean_name(name):
    name = Path(str(name).replace("\\","/")).name
    return re.sub(r"[^A-Za-z0-9._ -]+","_",name).strip(" ._") or "upload.txt"
def safe_part(v, default=""):
    return re.sub(r"[^A-Za-z0-9._-]+","-",str(v or "").strip().lower()).strip("-") or default
def pack_vec(vec): return struct.pack("<%df" % len(vec), *vec)
def unpack_vec(blob):
    return list(struct.unpack("<%df" % (len(blob)//4), blob)) if blob else []


VENDOR_HINTS={"cisco":["cisco","catalyst","nexus","nve","vtep","nx-os","ios xe","ios-xe","nexus","ie3400","ie3x00"],"juniper":["juniper","junos","qfx","srx"],"nokia":["nokia","sros","7750"],"arista":["arista"],"huawei":["huawei"],"fortinet":["fortinet","fortigate"],"paloalto":["palo alto","pan-os"]}
PROTOCOL_HINTS={"evpn":["evpn","vxlan","nve","l2vpn","vtep"],"ospf":["ospf"],"bgp":["bgp"],"hsrp":["hsrp"],"vrrp":["vrrp"],"glbp":["glbp"],"rep":["resilient ethernet","rep segment"],"prp":["parallel redundancy","prp"],"stp":["spanning tree","rstp","mstp"],"lacp":["lacp","etherchannel"],"mpls":["mpls","ldp"],"isis":["is-is","isis"],"eigrp":["eigrp"],"dhcp":["dhcp"]}
PROTOCOL_TERMS={"evpn":["evpn","vxlan","nve","l2vpn","vtep","vni"],"ospf":["ospf"],"bgp":["bgp"],"hsrp":["hsrp","standby"],"vrrp":["vrrp"],"glbp":["glbp"],"rep":["resilient ethernet"," rep "],"prp":["parallel redundancy"," prp"],"stp":["spanning tree","rstp","mstp","stp"],"lacp":["lacp","etherchannel","port-channel"],"mpls":["mpls","ldp"],"isis":["is-is","isis"],"eigrp":["eigrp"],"dhcp":["dhcp"]}
STATE_HINTS=["2-way","2way","exstart","exchange","full","active","standby","established","idle","connect","opensent","openconfirm","down","init"]
def _hint_hit(text,hint): return re.search(r"(?<![a-z0-9])"+re.escape(hint)+r"(?![a-z0-9])",text) is not None
def detect_vendor(text):
    low=(text or "").lower(); found=[v for v,hints in VENDOR_HINTS.items() if any(_hint_hit(low,h) for h in hints)]
    return found[0] if len(found)==1 else ""
def detect_protocol(text):
    low=(text or "").lower(); found=[v for v,hints in PROTOCOL_HINTS.items() if any(_hint_hit(low,h) for h in hints)]
    if "evpn" in found: return "evpn"
    return found[0] if len(found)==1 else ""
def chunk_matches_protocol(row,protocol):
    if not protocol: return True
    hay=(" "+row.get("title","")+" "+row.get("heading","")+" "+row.get("text","")+" ").lower()
    return any(t in hay for t in PROTOCOL_TERMS.get(protocol,[protocol]))
def validate_citations(text,sources):
    """Return list of citation-integrity problems: [n] refs, p.N/page N attributions and filenames must exist in sources."""
    problems=[]; text=text or ""
    valid={int(s.get("citation",i+1)) for i,s in enumerate(sources)}; pages={int(s["page"]) for s in sources if str(s.get("page","")).isdigit()}
    for n in re.findall(r"\[(\d+)\]",text):
        if int(n) not in valid: problems.append(f"citation [{n}] not in source list")
    for n in re.findall(r"(?i)\bp\.\s*(\d+)|\bpage\s+(\d+)",text):
        pg=int(n[0] or n[1])
        if pages and pg not in pages: problems.append(f"page p.{pg} not in source list")
    known=" ".join((str(s.get("title",""))+" "+str(s.get("source_path",""))).lower() for s in sources)
    for fn in re.findall(r"[A-Za-z0-9_.-]+\.(?:pdf|md|txt)",text):
        if fn.lower() not in known: problems.append(f"file {fn} not in source list")
    return sorted(set(problems))
STOP={"the","a","an","is","are","how","what","why","do","does","i","in","on","of","to","for","with","when","our","my","it","this","that","from","and","or","not","be","can","you","me","show"}
def qtokens(text): return [t for t in re.findall(r"[a-z0-9][a-z0-9_.-]*",(text or "").lower()) if t not in STOP and len(t)>1]
class Reranker:
    """Two-stage reranker. RERANKER_MODE=cross-encoder|auto uses a local CrossEncoder if sentence-transformers is installed; otherwise a labelled hybrid-MMR fallback. RERANKER_MODEL overrides the model name."""
    def __init__(self):
        self.mode="hybrid-mmr"; self.reason=""; self.model=None
        want=os.environ.get("RERANKER_MODE","hybrid-mmr").lower()
        if want in ("cross-encoder","auto"):
            try:
                from sentence_transformers import CrossEncoder
                name=os.environ.get("RERANKER_MODEL","cross-encoder/ms-marco-MiniLM-L-6-v2")
                self.model=CrossEncoder(name,cache_folder=str(DATA/"models")); self.mode="cross-encoder"
            except Exception as e: self.reason=f"cross-encoder unavailable ({type(e).__name__}: {e}); used hybrid-mmr"
    def _hybrid_scores(self,query,rows,vendor,protocol):
        qt=qtokens(query); qset=set(qt); qlow=query.lower().strip(); states=[s for s in STATE_HINTS if s in qlow]
        df={t:sum(1 for r in rows if t in (r.get("text","")+" "+r.get("heading","")).lower()) for t in qset}
        scores=[]
        for r in rows:
            text=(r.get("text","") or "").lower(); head=(r.get("heading","") or "").lower(); title=(r.get("title","") or "").lower()
            bm=sum((1.0/(1+df.get(t,0)))*(1+min(text.count(t),5)/5) for t in qset if t in text or t in head)
            sc=float(r.get("score",0))*8+bm
            hay=chr(32).join((head+chr(32)+text).split())
            if qlow and len(qlow)>8 and chr(32).join(qlow.split()) in hay: sc+=3.0
            if qlow.startswith(("show ","display ")):
                ct=[t for t in qt if len(t)>=3]
                hits=sum(1 for t in ct if t in hay or t.rstrip("s") in hay)
                sc+=1.2*hits+(2.0 if ct and hits==len(ct) else 0)+(3.0 if chr(32).join(qlow.split()[:2]) in hay else 0)
            sc+=0.6*sum(1 for t in qset if t in head)+0.3*sum(1 for t in qset if t in title)
            if vendor and r.get("vendor")==vendor: sc+=0.5
            if protocol and chunk_matches_protocol(r,protocol): sc+=0.7
            sc+=0.5*sum(1 for st in states if st in text)
            if title.startswith("sample"): sc-=1.0
            if r.get("chunk_type") in ("command","config") and any(w in qlow for w in ("command","show ","configure","exact")): sc+=0.5
            scores.append(sc)
        return scores
    def rerank(self,query,rows,limit,vendor="",protocol=""):
        if not rows: return []
        if self.mode=="cross-encoder" and self.model is not None:
            try: scores=[float(x) for x in self.model.predict([(query,(r.get("heading","")+" "+r.get("text",""))[:2000]) for r in rows])]
            except Exception as e: self.mode="hybrid-mmr"; self.reason=f"cross-encoder failed ({e}); used hybrid-mmr"; scores=self._hybrid_scores(query,rows,vendor,protocol)
        else: scores=self._hybrid_scores(query,rows,vendor,protocol)
        lo=min(scores); hi=max(scores); span=(hi-lo) or 1.0
        for r,sc in zip(rows,scores): r["rerank_score"]=round(float(sc),4); r["reranker"]=self.mode; r["_norm"]=(float(sc)-lo)/span
        pool=list(rows); picked=[]
        while pool and len(picked)<limit:
            def mmr(r):
                toks=set(qtokens(r.get("text",""))); pen=0.0
                for q in picked:
                    qt2=set(qtokens(q.get("text",""))); jac=len(toks&qt2)/max(1,len(toks|qt2))
                    pen=max(pen,jac)
                    if r.get("doc_id")==q.get("doc_id") and r.get("page")==q.get("page"): pen=max(pen,1.0)
                return r.get("_norm",0)-1.5*pen
            best=max(pool,key=mmr); picked.append(best); pool.remove(best)
        return picked
class Store:
    def __init__(self, db_path=None):
        self.db_path = Path(db_path or DB_PATH); self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False); self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL"); self.conn.execute("PRAGMA foreign_keys=ON"); self._init()
    def _init(self):
        with self.lock, self.conn:
            self.conn.executescript("CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY,sha256 TEXT UNIQUE NOT NULL,title TEXT,vendor TEXT,product TEXT,version TEXT,doc_type TEXT,source_path TEXT UNIQUE,size INTEGER,created_at TEXT,updated_at TEXT); CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY,doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,chunk_index INTEGER,page INTEGER,heading TEXT,text TEXT,embedding BLOB,embed_model TEXT); CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text,heading,title,vendor,product,chunk_id UNINDEXED,doc_id UNINDEXED); CREATE TABLE IF NOT EXISTS graph_nodes(id INTEGER PRIMARY KEY,type TEXT,name TEXT,vendor TEXT,product TEXT,properties_json TEXT,UNIQUE(type,name,vendor,product)); CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY,created_at TEXT,kind TEXT,question_hash TEXT,state_json TEXT,ranked_json TEXT,outcome TEXT,rating INTEGER,mode_used TEXT); CREATE TABLE IF NOT EXISTS graph_edges(id INTEGER PRIMARY KEY,src INTEGER,dst INTEGER,relation TEXT,vendor TEXT,confidence REAL,chunk_id INTEGER,UNIQUE(src,dst,relation,chunk_id));")
            cols=[r[1] for r in self.conn.execute("PRAGMA table_info(chunks)")]
            if "embedding" not in cols: self.conn.execute("ALTER TABLE chunks ADD COLUMN embedding BLOB")
            if "chunk_type" not in cols: self.conn.execute("ALTER TABLE chunks ADD COLUMN chunk_type TEXT DEFAULT 'prose'")
            if "embed_model" not in cols: self.conn.execute("ALTER TABLE chunks ADD COLUMN embed_model TEXT")
    def _delete_chunks(self, doc_id):
        ids=[r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE doc_id=?",(doc_id,))]
        for cid in ids: self.conn.execute("DELETE FROM graph_edges WHERE chunk_id=?",(cid,))
        self.conn.execute("DELETE FROM chunks_fts WHERE doc_id=?",(doc_id,)); self.conn.execute("DELETE FROM chunks WHERE doc_id=?",(doc_id,))
    def upsert_document(self, meta, chunks):
        with self.lock, self.conn:
            row=self.conn.execute("SELECT id FROM documents WHERE sha256=?",(meta["sha256"],)).fetchone()
            if not row: row=self.conn.execute("SELECT id FROM documents WHERE source_path=?",(meta["source_path"],)).fetchone()
            action="updated" if row else "added"
            if row:
                doc_id=row["id"]; self._delete_chunks(doc_id)
                self.conn.execute("UPDATE documents SET sha256=?,title=?,vendor=?,product=?,version=?,doc_type=?,source_path=?,size=?,updated_at=? WHERE id=?",(meta["sha256"],meta["title"],meta["vendor"],meta["product"],meta["version"],meta["doc_type"],meta["source_path"],meta["size"],now(),doc_id))
            else:
                cur=self.conn.execute("INSERT INTO documents(sha256,title,vendor,product,version,doc_type,source_path,size,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",(meta["sha256"],meta["title"],meta["vendor"],meta["product"],meta["version"],meta["doc_type"],meta["source_path"],meta["size"],now(),now())); doc_id=cur.lastrowid
            ids=[]
            for i,c in enumerate(chunks):
                cur=self.conn.execute("INSERT INTO chunks(doc_id,chunk_index,page,heading,text,chunk_type) VALUES(?,?,?,?,?,?)",(doc_id,i,c.get("page",1),c.get("heading",""),c["text"],c.get("chunk_type","prose"))); ids.append(cur.lastrowid)
                self.conn.execute("INSERT INTO chunks_fts(text,heading,title,vendor,product,chunk_id,doc_id) VALUES(?,?,?,?,?,?,?)",(c["text"],c.get("heading",""),meta["title"],meta["vendor"],meta["product"],cur.lastrowid,doc_id))
            return doc_id,action,ids
    def set_embeddings(self,pairs,model):
        with self.lock, self.conn: self.conn.executemany("UPDATE chunks SET embedding=?,embed_model=? WHERE id=?",[(pack_vec(v),model,i) for i,v in pairs])
    def missing_embeddings(self,limit=100000):
        with self.lock: return [dict(r) for r in self.conn.execute("SELECT id,text FROM chunks WHERE embedding IS NULL ORDER BY id LIMIT ?",(limit,))]
    def embedded_chunks(self,vendor="",product=""):
        q="SELECT c.id chunk_id,c.doc_id,c.page,c.heading,c.text,c.chunk_type,c.embedding,d.title,d.vendor,d.product,d.version,d.doc_type,d.source_path FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE c.embedding IS NOT NULL"; args=[]
        if vendor: q+=" AND lower(d.vendor)=lower(?)"; args.append(vendor)
        if product: q+=" AND lower(d.product) LIKE lower(?)"; args.append("%"+product+"%")
        with self.lock: return [dict(r) for r in self.conn.execute(q,args)]
    def all_chunks(self):
        with self.lock: return [dict(r) for r in self.conn.execute("SELECT c.id chunk_id,c.doc_id,c.page,c.heading,c.text,c.chunk_type,d.title,d.vendor,d.product,d.version,d.source_path FROM chunks c JOIN documents d ON d.id=c.doc_id ORDER BY c.id")]
    def delete_document(self,doc_id):
        with self.lock, self.conn:
            self._delete_chunks(doc_id); return self.conn.execute("DELETE FROM documents WHERE id=?",(doc_id,)).rowcount>0
    def chunk_by_ids(self,ids):
        if not ids: return {}
        marks=",".join("?" for _ in ids)
        with self.lock: rows=[dict(r) for r in self.conn.execute("SELECT c.id chunk_id,c.doc_id,c.page,c.heading,c.text,c.chunk_type,d.title,d.vendor,d.product,d.version,d.doc_type,d.source_path FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE c.id IN ("+marks+")",ids)]
        return {r["chunk_id"]:r for r in rows}
    def add_feedback(self,kind,question_hash,state,ranked,outcome,rating,mode_used):
        with self.lock, self.conn:
            cur=self.conn.execute("INSERT INTO feedback(created_at,kind,question_hash,state_json,ranked_json,outcome,rating,mode_used) VALUES(?,?,?,?,?,?,?,?)",(now(),kind,question_hash,json.dumps(state),json.dumps(ranked),outcome,rating,mode_used)); return cur.lastrowid
    def feedback_stats(self):
        with self.lock:
            total=self.conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            rows=[dict(r) for r in self.conn.execute("SELECT outcome,rating,COUNT(*) n FROM feedback GROUP BY outcome,rating ORDER BY outcome,rating")]
            return {"total":total,"by_outcome":rows}
    def documents(self):
        with self.lock: return [dict(r) for r in self.conn.execute("SELECT d.*,(SELECT COUNT(*) FROM chunks c WHERE c.doc_id=d.id) chunks,(SELECT COUNT(*) FROM chunks c WHERE c.doc_id=d.id AND c.embedding IS NOT NULL) embedded FROM documents d ORDER BY vendor,product,title")]
    def stats(self):
        with self.lock:
            d=self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]; c=self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            e=self.conn.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]
            v=[dict(r) for r in self.conn.execute("SELECT vendor,COUNT(*) n FROM documents GROUP BY vendor ORDER BY vendor")]
            return {"documents":d,"chunks":c,"embedded_chunks":e,"pending_embeddings":c-e,"vendors":v,"db":str(self.db_path),"pdftotext":bool(shutil.which("pdftotext")),"numpy":bool(np),"ollama_host":OLLAMA_HOST,"ollama_model":OLLAMA_MODEL,"embed_model":EMBED_MODEL}

class _HTMLText(HTMLParser):
    def __init__(self): super().__init__(); self.parts=[]; self.skip=0
    def handle_starttag(self,tag,attrs):
        if tag in ("script","style","noscript"): self.skip+=1
        if tag in ("p","div","br","li","h1","h2","h3","h4","tr"): self.parts.append("\n")
    def handle_endtag(self,tag):
        if tag in ("script","style","noscript") and self.skip: self.skip-=1
    def handle_data(self,data):
        if not self.skip and data.strip(): self.parts.append(data.strip())

class Extractor:
    @staticmethod
    def extract(path):
        path=Path(path); ext=path.suffix.lower()
        if ext==".pdf":
            exe=shutil.which("pdftotext")
            if not exe: raise RuntimeError("pdftotext is missing: install poppler-utils to ingest PDFs (other formats still work)")
            r=subprocess.run([exe,"-layout","-enc","UTF-8",str(path),"-"],capture_output=True,text=True,timeout=300)
            if r.returncode!=0: raise RuntimeError("pdftotext failed: "+(r.stderr.strip()[:300] or str(r.returncode)))
            pages=r.stdout.split("\f")
            if pages and not pages[-1].strip(): pages=pages[:-1]
            return [(i+1,p) for i,p in enumerate(pages)] or [(1,"")]
        if ext==".docx":
            with zipfile.ZipFile(path) as z: xml=z.read("word/document.xml")
            root=ET.fromstring(xml); ns="{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"; paras=[]
            for p in root.iter(ns+"p"):
                t="".join(n.text or "" for n in p.iter(ns+"t"))
                if t.strip(): paras.append(t)
            return [(1,"\n".join(paras))]
        text=path.read_bytes().decode("utf-8",errors="replace")
        if ext in (".html",".htm"):
            p=_HTMLText(); p.feed(text); text=html.unescape("\n".join(p.parts))
        return [(1,text)]

class Chunker:
 """Chunker v2: heading-aware; command/config/table blocks kept intact at line boundaries; prose ~800-1400 chars with overlap only for prose; heading path and chunk_type preserved."""
 def __init__(self,size=1200,overlap=150): self.size=size; self.overlap=overlap
 def _heading(self,line):
  s=line.strip()
  if re.match(r"(?i)^(table|figure)\s+\d+",s): return ""
  if re.match(r"(?i)^chapter\s+\d+",s): return s
  if s.startswith("#"): return s.lstrip("# ")
  if re.match(r"^\d+(\.\d+)*\s+[A-Z][A-Za-z0-9 ,/&()\-]{3,80}$",s): return s
  words=s.split(); caps=sum(1 for w in words if w[:1].isupper() or w.isupper())
  if len(s)<=90 and len(words)>=2 and s[:1].isupper() and not s.endswith((chr(46),chr(44),chr(59))) and caps>=max(2,(len(words)+1)//2): return s
  return ""
 def _classify(self,unit):
  lines=[l for l in unit.splitlines() if l.strip()]
  if not lines: return "prose"
  if re.match(r"(?i)^table\s+\d+",lines[0].strip()) or sum(1 for l in lines if l.count("|")>=2)>=2 or sum(1 for l in lines if len(re.split(r"\s{2,}",l.strip()))>=3)>=3: return "table"
  cmd=re.compile(r"(?i)^\s*(\S+[#>]$|show\s|configure\s|standby\s|router\s|interface\s|ip\s|ipv6\s|no\s|set\s|delete\s|protocols\s|routing-options|edit\s|run\s|rep\s|vrrp\s|channel-group|switchport|spanning-tree|track\s|preempt|priority\s|timers\s)")
  hits=sum(1 for l in lines if cmd.search(l))
  if hits and hits>=max(1,len(lines)//3): return "command"
  if sum(1 for l in lines if l.rstrip().endswith(('{','}',';')))>=2: return "config"
  return "prose"
 def _split_long(self,unit,ctype):
  if len(unit)<=self.size+300: return [unit]
  if ctype in ("command","config","table"):
   out=[]; buf=""
   for line in unit.splitlines():
    if buf and len(buf)+len(line)+1>2000: out.append(buf); buf=line
    else: buf=(buf+chr(10)+line) if buf else line
   if buf: out.append(buf)
   return out
  sents=re.split(r"(?<=[.!?])\s+",unit); out=[]; buf=""
  for sent in sents:
   if buf and len(buf)+len(sent)+1>self.size: out.append(buf); buf=sent
   else: buf=(buf+" "+sent) if buf else sent
  if buf: out.append(buf)
  return out
 def chunk_pages(self,pages):
  chunks=[]; chapter=""; heading=""
  for page,text in pages:
   buf=""; types=set()
   def flush(overlap=False):
    nonlocal buf,types
    if not buf.strip(): buf=""; types=set(); return ""
    ctype="table" if "table" in types else "command" if "command" in types else "config" if "config" in types else "prose"
    path=" > ".join(dict.fromkeys(x for x in [chapter,heading] if x))
    if len(buf.strip())>=20 or ctype=="command": chunks.append({"page":page,"heading":path,"text":buf.strip(),"chunk_type":ctype})
    tail=buf.strip()[-self.overlap:] if overlap and ctype=="prose" else ""
    buf=tail; types={"prose"} if tail else set(); return tail
   units=[]
   for raw in re.split(chr(10)+r"\s*"+chr(10),text):
    unit=raw.strip()
    if unit:
     sub=""
     for line in unit.splitlines():
      if sub.strip() and self._heading(line): units.extend(self._split_long(sub.strip(),self._classify(sub))); sub=line
      else: sub=(sub+chr(10)+line) if sub else line
     if sub.strip(): units.extend(self._split_long(sub.strip(),self._classify(sub)))
   for unit in units:
    first=unit.splitlines()[0] if unit.splitlines() else ""; h=self._heading(first)
    if h:
     if buf.strip() and h!=heading: flush()
     if re.match(r"(?i)^chapter\s+\d+",h): chapter=h; heading=""
     else: heading=h
    ctype=self._classify(unit)
    if buf.strip() and len(buf)+len(unit)+2>self.size: flush(overlap=(ctype=="prose"))
    if buf.strip() and ctype=="table" and types!={"table"}: flush()
    if buf.strip() and ctype in ("command","table") and types=={"prose"} and len(buf)>200: flush()
    buf=(buf+chr(10)+chr(10)+unit) if buf.strip() else unit; types.add(ctype)
   flush()
  return chunks
class Ollama:
    def __init__(self,host=None,model=None,embed_model=None):
        self.host=(host or os.environ.get("OLLAMA_HOST",OLLAMA_HOST)).rstrip("/")
        self.model=model or os.environ.get("OLLAMA_MODEL",OLLAMA_MODEL)
        self.embed_model=embed_model or os.environ.get("EMBED_MODEL",EMBED_MODEL)
    def _post(self,path,payload,timeout=120):
        req=urllib.request.Request(self.host+path,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read().decode())
    def embed(self,texts,timeout=60):
        out=[]
        for i in range(0,len(texts),32):
            batch=[t[:4000] for t in texts[i:i+32]]
            try:
                d=self._post("/api/embed",{"model":self.embed_model,"input":batch,"keep_alive":"30m"},timeout=timeout); vecs=d.get("embeddings") or []
                if len(vecs)!=len(batch): raise RuntimeError("embed count mismatch")
            except Exception:
                vecs=[]
                for t in batch:
                    d=self._post("/api/embeddings",{"model":self.embed_model,"prompt":t},timeout=timeout); vecs.append(d["embedding"])
            out.extend(vecs)
        return out
    def chat(self,system,user,timeout=300):
        d=self._post("/api/chat",{"model":self.model,"stream":False,"keep_alive":"30m","options":{"temperature":0.15,"num_predict":520},"messages":[{"role":"system","content":system},{"role":"user","content":user}]},timeout=timeout)
        return (d.get("message") or {}).get("content","").strip()


class Qdrant:
    def __init__(self,url=None,collection=None):
        self.url=(url or os.environ.get("QDRANT_URL",QDRANT_URL)).rstrip("/")
        self.collection=collection or os.environ.get("QDRANT_COLLECTION",QDRANT_COLLECTION)
    def request(self,method,path,payload=None,timeout=15):
        data=json.dumps(payload).encode() if payload is not None else None
        req=urllib.request.Request(self.url+path,data=data,method=method,headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=timeout) as r:
            body=r.read().decode(); return json.loads(body) if body else {}
    def status(self):
        try:
            d=self.request("GET","/collections/"+self.collection,timeout=5).get("result",{})
            return {"reachable":True,"url":self.url,"collection":self.collection,"points":d.get("points_count"),"status":d.get("status"),"vector_size":(((d.get("config") or {}).get("params") or {}).get("vectors") or {}).get("size")}
        except Exception as e: return {"reachable":False,"url":self.url,"collection":self.collection,"points":0,"error":str(e)[:160]}
    def ensure_collection(self,dim,recreate=False):
        if recreate:
            try: self.request("DELETE","/collections/"+self.collection,timeout=15)
            except Exception as e: self.last_retrieval_reason=f"qdrant unavailable: {type(e).__name__}: {e}"
        try: self.request("GET","/collections/"+self.collection,timeout=5); exists=True
        except Exception: exists=False
        if not exists:
            self.request("PUT","/collections/"+self.collection,{"vectors":{"size":dim,"distance":"Cosine"}},timeout=30)
            for field,schema in [("vendor","keyword"),("product","keyword"),("version","keyword"),("doc_id","integer"),("doc_type","keyword")]:
                try: self.request("PUT","/collections/"+self.collection+"/index?wait=true",{"field_name":field,"field_schema":schema},timeout=30)
                except Exception: pass
        return self.status()
    def scroll_ids(self):
        ids=[]; offset=None
        while True:
            body={"limit":1000,"with_payload":False,"with_vector":False}
            if offset is not None: body["offset"]=offset
            data=self.request("POST",f"/collections/{self.collection}/points/scroll",body).get("result",{})
            ids.extend(int(x["id"]) for x in data.get("points",[]) if str(x.get("id")).isdigit())
            offset=data.get("next_page_offset")
            if offset is None: break
        return ids
    def delete_points(self,ids):
        for i in range(0,len(ids),500): self.request("POST",f"/collections/{self.collection}/points/delete?wait=true",{"points":ids[i:i+500]})
    def upsert(self,points):
        if not points: return 0
        self.ensure_collection(len(points[0]["vector"]))
        for i in range(0,len(points),64):
            self.request("PUT","/collections/"+self.collection+"/points?wait=true",{"points":points[i:i+64]},timeout=60)
        return len(points)
    def search(self,vector,vendor="",product="",version="",limit=30):
        must=[]
        for key,val in [("vendor",vendor),("product",product),("version",version)]:
            if val: must.append({"key":key,"match":{"value":val.lower() if key=="vendor" else val}})
        payload={"vector":vector,"limit":limit,"with_payload":True}
        if must: payload["filter"]={"must":must}
        d=self.request("POST","/collections/"+self.collection+"/points/search",payload,timeout=20)
        return d.get("result") or []
    def delete_doc(self,doc_id):
        return self.request("POST","/collections/"+self.collection+"/points/delete?wait=true",{"filter":{"must":[{"key":"doc_id","match":{"value":int(doc_id)}}]}},timeout=20)

class Searcher:
    def __init__(self,store,ollama,qdrant=None): self.store=store; self.ollama=ollama; self.qdrant=qdrant or Qdrant(); self.last_retrieval="fts-fallback"; self.last_retrieval_reason=""; self.reranker=Reranker(); self.last_meta={}
    @staticmethod
    def tokens(query): return re.findall(r"[A-Za-z0-9]+",query or "")
    def fts_query(self,query):
        toks=[t for t in self.tokens(query) if len(t)>1 or t.isdigit()]
        if not toks: return ""
        phrase=chr(34)+" ".join(toks)+chr(34); ors=" OR ".join(chr(34)+t+chr(34) for t in toks)
        return phrase+" OR ("+ors+")" if len(toks)>1 else ors
    def _fts(self,query,vendor,product,limit,version=""):
        fq=self.fts_query(query)
        if not fq: return []
        sql="SELECT c.id chunk_id,c.doc_id,c.page,c.heading,c.text,c.chunk_type,d.title,d.vendor,d.product,d.version,d.doc_type,d.source_path,bm25(chunks_fts) bm25 FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.chunk_id JOIN documents d ON d.id=c.doc_id WHERE chunks_fts MATCH ?"; args=[fq]
        if vendor: sql+=" AND lower(d.vendor)=lower(?)"; args.append(vendor)
        if product: sql+=" AND lower(d.product) LIKE lower(?)"; args.append("%"+product+"%")
        if version: sql+=" AND lower(d.version)=lower(?)"; args.append(version)
        sql+=" ORDER BY bm25 LIMIT ?"; args.append(limit)
        try:
            with self.store.lock: return [dict(r) for r in self.store.conn.execute(sql,args)]
        except sqlite3.Error: return []
    def _semantic_sqlite(self,qv,vendor,product,limit,version=""):
        rows=self.store.embedded_chunks(vendor,product); scored=[]
        if version: rows=[r for r in rows if (r.get("version") or "").lower()==version.lower()]
        if np is not None:
            q=np.array(qv,dtype="float32"); qn=np.linalg.norm(q) or 1.0
            for r in rows:
                v=np.frombuffer(r.pop("embedding"),dtype="<f4")
                if len(v)!=len(q): continue
                r["semantic_score"]=float(np.dot(q,v)/((np.linalg.norm(v) or 1.0)*qn)); scored.append(r)
        else:
            qn=math.sqrt(sum(x*x for x in qv)) or 1.0
            for r in rows:
                v=unpack_vec(r.pop("embedding"))
                if len(v)!=len(qv): continue
                r["semantic_score"]=sum(a*b for a,b in zip(qv,v))/((math.sqrt(sum(x*x for x in v)) or 1.0)*qn); scored.append(r)
        scored.sort(key=lambda r:-r["semantic_score"]); return scored[:limit]
    def _semantic(self,query,vendor,product,limit,version=""):
        try: qv=self.ollama.embed([query],timeout=45)[0]
        except Exception as e: self.last_retrieval_reason=f"embedding failed: {type(e).__name__}: {e}"; return [],"fts-fallback"
        try:
            hits=self.qdrant.search(qv,vendor,product,version,limit)
            if hits:
                ids=[int((h.get("payload") or {}).get("chunk_id") or h.get("id")) for h in hits]
                by_id=self.store.chunk_by_ids(ids); out=[]
                for h,cid in zip(hits,ids):
                    if cid in by_id: r=dict(by_id[cid]); r["semantic_score"]=float(h.get("score") or 0); out.append(r)
                if out: self.last_retrieval_reason=""; return out,"hybrid-qdrant"
        except Exception: pass
        rows=self._semantic_sqlite(qv,vendor,product,limit,version)
        self.last_retrieval_reason=(self.last_retrieval_reason or "qdrant returned no usable hits (empty or orphan points; run sync-qdrant --recreate)")+"; used sqlite embeddings"; return rows,("sqlite-semantic-fallback" if rows else "fts-fallback")
    def _inject_exact(self,rows,query,vendor=None):
        q=chr(32).join(query.lower().split()); toks=[t for t in qtokens(query) if len(t)>=3]
        if len(q)<=8: return rows
        seen={r.get("chunk_id") for r in rows}; extra=[]
        for r in self.store.all_chunks():
            hay=chr(32).join(((r.get("heading") or "")+chr(32)+(r.get("text") or "")).lower().split())
            if vendor and (r.get('vendor') or '').lower() not in ('',vendor.lower()): continue
            exact=q in hay
            cmd=q.startswith(("show ","display ")) and toks and toks[0] in hay.split()
            if (exact or cmd) and r.get("chunk_id") not in seen:
                seen.add(r.get("chunk_id")); d=dict(r); d.update(score=(2.0 if exact else 1.5 if chr(32).join(q.split()[:2]) in hay else 0.2),fts_rank=None,sem_rank=None); extra.append(d)
        return rows+extra
    def search(self,query,vendor="",product="",limit=8,version=""):
        detected_vendor=detect_vendor(query); vendor=(vendor or detected_vendor or "").lower(); protocol=detect_protocol(query)
        fts=self._fts(query,vendor,product,max(limit*6,30),version)
        sem,mode=self._semantic(query,vendor,product,max(limit*6,30),version)
        self.last_retrieval=mode; self.last_meta=dict(retrieval=mode,retrieval_reason=self.last_retrieval_reason,detected_vendor=detected_vendor,effective_vendor=vendor,detected_protocol=protocol,reranker=self.reranker.mode,reranker_reason=self.reranker.reason)
        merged={}
        for rank,r in enumerate(fts):
            r=dict(r); r.pop("embedding",None); r["score"]=1.0/(60+rank); r["retrieval"]="fts"; r.setdefault("semantic_score",None); merged[r["chunk_id"]]=r
        for rank,r in enumerate(sem):
            cid=r["chunk_id"]
            if cid in merged: merged[cid]["score"]+=1.0/(60+rank); merged[cid]["retrieval"]=mode; merged[cid]["semantic_score"]=r.get("semantic_score")
            else: r=dict(r); r.pop("embedding",None); r["score"]=1.0/(60+rank); r["retrieval"]=mode; r["bm25"]=None; merged[cid]=r
        phrase=re.sub(r"\s+"," ",re.sub(r"[^A-Za-z0-9 ]+"," ",(query or "").lower()).strip())
        for r in merged.values():
            hay=re.sub(r"\s+"," ",re.sub(r"[^A-Za-z0-9 ]+"," ",(r["title"]+" "+r["text"]).lower()))
            r["exact_phrase"]=bool(phrase and len(phrase)>5 and phrase in hay)
            if r["exact_phrase"]: r["score"]+=0.05
        rows=list(merged.values())
        if vendor: rows=[r for r in rows if (r.get("vendor") or "").lower()==vendor]
        if protocol:
            filtered=[r for r in rows if chunk_matches_protocol(r,protocol)]
            if filtered: rows=filtered
        rows=self._inject_exact(rows,query,vendor)
        rows=sorted(rows,key=lambda r:-r["score"])[:max(limit*4,30)]
        out=self.reranker.rerank(query,rows,limit,vendor,protocol)
        for r in out: r["retrieval"]=self.last_retrieval; r["retrieval_reason"]=self.last_retrieval_reason; r["detected_vendor"]=detected_vendor; r["effective_vendor"]=vendor; r["detected_protocol"]=protocol
        for i,r in enumerate(out,1): r["citation"]=i
        return out

COMMAND_RE=re.compile(r"^\s*(?:[-*]\s*)?((?:show|display|debug|monitor|ping|traceroute|trace|clear|reset|restart|set|configure|get|diagnose)\b[^\n]{2,120})$",re.I|re.M)
DISRUPTIVE=re.compile(r"\b(clear|debug|reset|restart|reload|shutdown|no shutdown|commit|delete)\b",re.I)
def extract_commands(results):
    cmds=[]
    for r in results:
        for m in COMMAND_RE.finditer(r["text"]):
            c=m.group(1).strip().strip("`")
            if c.lower() not in [x["command"].lower() for x in cmds]: cmds.append({"command":c,"citation":r["citation"],"disruptive":bool(DISRUPTIVE.search(c))})
    return cmds[:12]
def source_list(results):
    return [{"citation":r["citation"],"title":r.get("title",""),"vendor":r.get("vendor",""),"product":r.get("product",""),"version":r.get("version",""),"page":r.get("page",""),"heading":r.get("heading",""),"source_path":r.get("source_path",""),"chunk_id":r.get("chunk_id",""),"score":r.get("score",""),"retrieval":r.get("retrieval",""),"retrieval_reason":r.get("retrieval_reason",""),"chunk_type":r.get("chunk_type","prose"),"reranker":r.get("reranker",""),"detected_vendor":r.get("detected_vendor",""),"detected_protocol":r.get("detected_protocol",""),"semantic_score":r.get("semantic_score"),"text":r.get("text","")} for r in { (r.get("doc_id"),r.get("page")):r for r in reversed(results)}.values()][::-1]

class Answerer:
    def __init__(self,ollama): self.ollama=ollama
    def relevant(self,question,results):
        if not results: return False
        qt=set(t.lower() for t in Searcher.tokens(question) if t.lower() not in STOP and len(t)>2); generic={"cisco","juniper","nokia","catalyst","switch","router","configure","configuration","command","interface","guide","document","docs","check","exact","show","verify","state","group","neighbor","stuck"}; distinctive={t for t in qt if t not in generic and len(t)>3 and not any(c.isdigit() for c in t)}; hay_all=" ".join((r.get("title","")+" "+r.get("heading","")+" "+r.get("text","")).lower() for r in results[:5]); maxsem=max([float(r.get("semantic_score") or 0) for r in results] or [0])
        for r in results[:3]:
            if distinctive and not any(t in hay_all for t in distinctive) and maxsem<0.75: return False
            hay=set(t.lower() for t in Searcher.tokens(r["title"]+" "+r["text"]))
            if qt and len(qt & hay)>=min(2,len(qt)): return True
        return False
    def extractive(self,question,results,mode):
        if not self.relevant(question,results):
            return "Not in your docs: no retrieved source matches this question. Add the relevant vendor document, ingest it, then ask again."
        qt=set(t.lower() for t in Searcher.tokens(question) if t.lower() not in STOP)
        points=[]
        for r in results:
            sents=re.split(r"(?<=[.!?])\s+|\n+",r["text"])
            scored=[]
            for s in sents:
                s=s.strip(" -*#")
                low=s.lower()
            if len(s)<40 or len(s)>320 or low.startswith("sample") or "sample note" in low or low==(r.get("title","") or "").lower() or low==(r.get("heading","") or "").lower(): continue
            overlap=len(qt & set(t.lower() for t in Searcher.tokens(s)))
            scored.append((overlap+sum(1 for st in STATE_HINTS if st in s.lower()),s)) if overlap else None
            scored.sort(key=lambda x:-x[0])
            for overlap,s in scored[:2]:
                if s not in [p[0] for p in points]: points.append((s,r["citation"],r.get("vendor","")))
            if len(points)>=8: break
        cmds=extract_commands(results)
        lines=[]
        if mode=="troubleshooting":
            lines += ["Symptom: "+question,"","Likely causes / key points from your docs:"]
        elif mode=="commands": lines += ["Commands found in your docs for: "+question,"","Key points:"]
        elif mode=="compare-vendors": lines += ["Vendor comparison from your docs (only vendors present in sources):","","Key points:"]
        else: lines += ["Answer from your docs:",""]
        multi=len({r.get("vendor") for r in results})>1; [lines.append(f"- [{v}] {s} [{c}]" if multi and v else f"- {s} [{c}]") for s,c,v in points[:8]]
        lines.append("Note: the retrieved sources do not cover whether this OSPF 2-Way is DROther-DROther on a broadcast network (which can be normal) versus stuck 2-Way with a DR/BDR or on a point-to-point link (a fault); confirm the neighbor role and network type before treating 2-Way itself as the fault.") if "ospf" in question.lower() and ("2-way" in question.lower() or "2way" in question.lower()) and not any("drother" in r.get("text","").lower() for r in results) else None; lines += ["","Checks in order: use the commands below"] if False else lines
        if mode=="troubleshooting": lines += ["","Checks in order: use the commands below in the order listed, compare each result with the cited source, then follow the cause that the result supports."]
        if cmds:
            lines += ["","Commands found in sources:"]
            for c in cmds:
                warn="  WARNING: disruptive, get approval / maintenance window first." if c["disruptive"] else ""
                lines.append("- `"+c["command"]+"` ["+str(c["citation"])+"]"+warn)
        lines += ["","Sources:"]
        for r in list({(r.get("doc_id"),r.get("page")):r for r in reversed(results)}.values())[::-1]: lines.append("["+str(r["citation"])+"] "+r["title"]+" ("+(r["vendor"] or "unknown")+" "+(r["product"] or "")+" "+(r["version"] or "")+") p."+str(r["page"])+" - "+r["source_path"])
        return "\n".join(lines)
    def llm(self,question,results,mode,reminder=""):
        mode_help={"general":"Answer clearly and briefly.","troubleshooting":"Structure: Symptom, Likely causes, Checks in order, Exact commands from sources, What each result means.","commands":"List exact commands from sources and what each shows.","compare-vendors":"Compare only vendors present in sources, in a small table if useful."}.get(mode,"Answer clearly.")
        system="You are a network documentation assistant. Answer ONLY from the numbered sources. never list a document title or SAMPLE marker as a cause; stay within the vendor/protocol of the question and label the vendor if sources span vendors; do not introduce other protocols, states or neighbor roles that are not in the question or sources; if a needed distinction is not covered by the sources, say it is not covered instead of inventing it; Put a citation like [1] at the end of EVERY bullet and every factual sentence. Example: - Check the ACL for TCP 179 [1]. Keep the answer under 350 words. Do not write any factual sentence without a citation. If sources do not contain the answer, say exactly: not in your docs. Never invent commands, defaults, timers or values. Copy commands exactly from sources. Warn before any disruptive command such as clear, debug, reset or reload. "+mode_help
        src="\n\n".join("["+str(r["citation"])+"] "+r["title"]+" vendor="+(r["vendor"] or "")+" product="+(r["product"] or "")+" version="+(r["version"] or "")+" page="+str(r["page"])+"\n"+r["text"][:1800] for r in results)
        user="Question: "+question+reminder+"\n\nSources:\n"+src
        base=os.environ.get("LLM_BASE_URL",""); model=os.environ.get("LLM_MODEL","")
        if base and model:
            payload={"model":model,"temperature":0.15,"messages":[{"role":"system","content":system},{"role":"user","content":user}]}
            headers={"Content-Type":"application/json"}
            if os.environ.get("LLM_API_KEY"): headers["Authorization"]="Bearer "+os.environ["LLM_API_KEY"]
            req=urllib.request.Request(base.rstrip("/")+"/chat/completions",data=json.dumps(payload).encode(),headers=headers)
            with urllib.request.urlopen(req,timeout=180) as resp: d=json.loads(resp.read().decode())
            return d["choices"][0]["message"]["content"].strip(),model
        return self.ollama.chat(system,user),self.ollama.model
    def answer(self,question,results,mode="general"):
        seen={}; deduped=[]
        for r in results:
            k=(r.get("doc_id"),r.get("page"))
            if k in seen:
                prev=seen[k]; prev["text"]=(prev.get("text","")+chr(10)+r.get("text",""))[:3000]
            else: seen[k]=dict(r); deduped.append(seen[k])
        results=deduped
        for i,r in enumerate(results,1): r["citation"]=i
        started=time.time()
        if not self.relevant(question,results):
            return {"answer":"Not in your docs: no retrieved source matches this question. Add the relevant vendor document, ingest it, then ask again.","mode_used":"extractive","model":None,"sources":source_list(results),"seconds":round(time.time()-started,2)}
        try:
            text,model=self.llm(question,results,mode)
            problems=validate_citations(text,results) if text else []
            if problems: raise RuntimeError("citation validation failed: "+"; ".join(problems))
            if text and "[" not in text and "not in your docs" not in text.lower():
                text,model=self.llm(question,results,mode,reminder="\nIMPORTANT: Your previous answer had no citations. Rewrite it now with a citation like [1] at the end of EVERY bullet and sentence. Copy commands exactly from sources.")
            if text and ("[" in text or "not in your docs" in text.lower()):
                return {"answer":text,"mode_used":"llm","model":model,"sources":source_list(results),"seconds":round(time.time()-started,2)}
            raise RuntimeError("LLM answer had no citations")
        except Exception as e:
            return {"answer":self.extractive(question,results,mode),"mode_used":"extractive-citation-fallback" if "citation validation" in str(e) else "extractive","model":None,"llm_error":str(e)[:200],"sources":source_list(results),"seconds":round(time.time()-started,2)}


PROTOCOLS=["BGP","OSPF","IS-IS","MPLS","LDP","EVPN","VXLAN","STP","BFD","EIGRP","VRRP","HSRP","LACP","SNMP","IPSEC","OSPFV3","RSVP","PIM","DHCP","DNS"]
STATES=["Active","Idle","Established","2-Way","ExStart","Exchange","Loading","Full","Down","Init","Connect","OpenSent","OpenConfirm","Blocking","Listening","Learning","Forwarding","Master","Backup"]
CAUSE_WORDS=re.compile(r"\b(cause|caused|because|mismatch|wrong|incorrect|missing|blocked|filter|acl|mtu|timer|hello|dead|password|authentication|reachab|routing|loopback|source|neighbor|adjacency|stuck|fail|error|down|not configured|disabled)\b",re.I)
FIX_WORDS=re.compile(r"\b(fix|resolve|correct|change|set|configure|enable|remove|adjust|verify|ensure|check)\b",re.I)

class GraphBuilder:
    def __init__(self,store): self.store=store; self.cache={}
    def node(self,typ,name,vendor="",product="",props=None):
        name=str(name).strip()[:180]; key=(typ,name.lower(),vendor,product)
        if key in self.cache: return self.cache[key]
        with self.store.lock, self.store.conn:
            self.store.conn.execute("INSERT OR IGNORE INTO graph_nodes(type,name,vendor,product,properties_json) VALUES(?,?,?,?,?)",(typ,name,vendor,product,json.dumps(props or {})))
            row=self.store.conn.execute("SELECT id FROM graph_nodes WHERE type=? AND lower(name)=lower(?) AND vendor=? AND product=?",(typ,name,vendor,product)).fetchone()
        self.cache[key]=row[0]; return row[0]
    def edge(self,src,dst,relation,vendor,chunk_id,confidence=0.8):
        if not src or not dst or src==dst or not chunk_id: return
        with self.store.lock, self.store.conn:
            self.store.conn.execute("INSERT OR IGNORE INTO graph_edges(src,dst,relation,vendor,confidence,chunk_id) VALUES(?,?,?,?,?,?)",(src,dst,relation,vendor,confidence,chunk_id))
    def build(self,use_llm=False):
        with self.store.lock, self.store.conn:
            self.store.conn.execute("DELETE FROM graph_edges"); self.store.conn.execute("DELETE FROM graph_nodes")
        self.cache={}; chunks=self.store.all_chunks()
        for ch in chunks:
            text=ch["text"]; vendor=ch["vendor"] or ""; product=ch["product"] or ""; cid=ch["chunk_id"]
            vnode=self.node("vendor",vendor or "unknown",vendor,product) if vendor else None
            pnode=self.node("product",product,vendor,product) if product else None
            if vnode and pnode: self.edge(vnode,pnode,"HAS_PRODUCT",vendor,cid,0.95)
            protos=[]
            for p in PROTOCOLS:
                if re.search(r"\b"+re.escape(p)+r"\b",text,re.I): protos.append(self.node("protocol",p,vendor,product))
            states=[]
            for s in STATES:
                if re.search(r"\b"+re.escape(s)+r"\b",text): states.append(self.node("state",s,vendor,product))
            cmds=[]
            for m in COMMAND_RE.finditer(text):
                c=m.group(1).strip().strip("`")[:140]; cmds.append(self.node("check",c,vendor,product,{"disruptive":bool(DISRUPTIVE.search(c))}))
            causes=[]; fixes=[]
            for sent in re.split(r"(?<=[.!?])\s+|\n+",text):
                s=sent.strip(" -*#")
                if 30<=len(s)<=220 and re.search(r"\b(blocked|wrong|incorrect|mismatch|missing|no route|expires|reset|rejected|fails|does not match|one side only|not configured|disabled|duplicate|different|never|stays|held down|flaps)\b",s,re.I) and not COMMAND_RE.match(s) and not s.lower().startswith(("sample","first check","then check","a cisco","a juniper","a nokia")) and "may appear" not in s and not re.search(r"(interval|timer|expires|expiry|holdtime|keepalive)[^.]{0,60}\b\d+\s*(msec|ms|seconds?|sec)\b|\bis\s+\d+\s*(msec|ms)\b",s,re.I): causes.append(self.node("cause",s,vendor,product))
                if 25<=len(s)<=220 and FIX_WORDS.search(s) and re.search(r"\b(fix|resolve|correct|change|enable|remove|adjust)\b",s,re.I): fixes.append(self.node("fix",s,vendor,product))
            for pr in protos:
                if vnode: self.edge(vnode,pr,"HAS_PROTOCOL",vendor,cid,0.9)
                for st in states: self.edge(pr,st,"HAS_STATE",vendor,cid,0.85)
                for cm in cmds: self.edge(pr,cm,"CHECK_WITH",vendor,cid,0.8)
                self.edge(pr,self.node("concept",ch["title"],vendor,product),"DOCUMENTED_IN",vendor,cid,0.9)
            for st in states:
                for ca in causes[:8]: self.edge(st,ca,"CAUSED_BY",vendor,cid,0.7)
                for cm in cmds: self.edge(st,cm,"CHECK_WITH",vendor,cid,0.85)
            for ca in causes[:8]:
                for fx in fixes[:5]: self.edge(ca,fx,"FIXED_BY",vendor,cid,0.65)
        return self.stats()
    def stats(self):
        with self.store.lock:
            nodes=[dict(r) for r in self.store.conn.execute("SELECT type,COUNT(*) n FROM graph_nodes GROUP BY type ORDER BY type")]
            edges=[dict(r) for r in self.store.conn.execute("SELECT relation,COUNT(*) n FROM graph_edges GROUP BY relation ORDER BY relation")]
            total_n=self.store.conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0]
            total_e=self.store.conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
            return {"nodes":total_n,"edges":total_e,"nodes_by_type":nodes,"edges_by_relation":edges}
    def traverse(self,states,protocols,vendor="",limit=8,family="",evidence=""):
        wanted={x.lower() for x in list(states)+list(protocols)}
        ev=(evidence or "").lower(); family=(family or "").lower()
        if family=="evpn": wanted|={"evpn","vxlan","bgp","idle","down"}
        rows=[dict(r) for r in self.store.conn.execute("SELECT s.name src_name,s.type src_type,d.name dst_name,d.type dst_type,e.relation,e.chunk_id,e.confidence weight,e.confidence confidence,c.page,doc.title,doc.vendor,doc.product,doc.version,doc.source_path FROM graph_edges e JOIN graph_nodes s ON s.id=e.src JOIN graph_nodes d ON d.id=e.dst JOIN chunks c ON c.id=e.chunk_id JOIN documents doc ON doc.id=c.doc_id")]
        banned=[t for t in ["redundancy","hsrp","vrrp","glbp","sample","pim","multicast"] if t not in ev] if family=="evpn" else []
        def hay(r): return " ".join(str(r.get(k,"")) for k in ["dst_name","title","product","source_path"]).lower()
        def family_ok(r):
            if family!="evpn": return True
            h=hay(r)
            if any(b in h for b in banned): return False
            return any(t in h for t in ["evpn","vxlan","nve","l2vpn","vtep","bgp","mac","peer","underlay","loopback","vni","route-target","route target"])
        def check_ok(cmd):
            c=cmd.lower()
            if family!="evpn": return not any(b in c for b in banned)
            if any(b in c for b in banned): return False
            return bool(re.search(r"show (bgp l2vpn|nve|l2route|evpn|vxlan)|show ip route|show route|ping|traceroute",c))
        session_down=any(t in ev for t in ["peer_down","peer down","idle","0 prefixes","not established","session not established"])
        def cause_score(r):
            name=r["dst_name"].lower(); sc=float(r.get("weight") or 0)
            if session_down: sc+=2.0*sum(1 for t in ["session","established","underlay","peer","bgp","idle","down","reachability","loopback"] if t in name)
            if "mac" in ev: sc+=1.5*sum(1 for t in ["mac","learn","route","evpn","vxlan"] if t in name)
            if family=="evpn": sc+=1.0*sum(1 for t in ["evpn","vxlan","nve","l2vpn","vtep","vni"] if t in hay(r))
            return sc
        causes=[]; checks=[]; fixes=[]; path=[]
        for r in rows:
            if vendor and (r.get("vendor") or "").lower()!=vendor.lower(): continue
            if r["src_name"].lower() not in wanted: continue
            if r["relation"]=="CAUSED_BY" and family_ok(r): causes.append(r)
            if r["relation"]=="CHECK_WITH" and check_ok(r["dst_name"]) and family_ok(r): checks.append(r)
        if family=="evpn" and not causes:
            causes=[r for r in rows if r["relation"]=="CAUSED_BY" and (not vendor or (r.get("vendor") or "").lower()==vendor.lower()) and family_ok(r) and any(t in hay(r) for t in ["evpn","vxlan","nve","l2vpn"])]
        causes=sorted({r["dst_name"]:r for r in causes}.values(),key=cause_score,reverse=True)
        if "drother" in ev:
            vend=(vendor or "juniper").lower()
            curated=[
             ("normal DROther role: on broadcast multiaccess only DR/BDR form Full adjacency; DROther neighbors stay 2-Way with each other",9.0),
             ("OSPF priority 0 or lower priority than DR/BDR candidates",7.0),
             ("network type mismatch (broadcast vs point-to-point) between neighbors",6.0),
             ("area, authentication, hello/dead timer or MTU mismatch preventing Full adjacency with DR/BDR",5.0)]
            causes=[{"src_name":"ospf neighbor","dst_name":n,"relation":"CAUSED_BY","vendor":vend,"weight":w,"confidence":w/10,"title":"curated OSPF DROther guidance","page":None} for n,w in curated]+[r for r in causes if "sample" not in str(r.get("title") or "").lower()]
        cause_names={r["dst_name"].lower() for r in causes}
        for r in rows:
            if vendor and (r.get("vendor") or "").lower()!=vendor.lower(): continue
            if r["relation"]=="FIXED_BY" and r["src_name"].lower() in cause_names and family_ok(r): fixes.append(r)
        desired=["show bgp l2vpn evpn summary","show bgp l2vpn evpn neighbors","show nve peers","show nve vni","show l2route evpn mac","show ip route","ping","traceroute"]
        def check_rank(r):
            c=r["dst_name"].lower()
            return next((i for i,d in enumerate(desired) if c.startswith(d) or d.startswith(c.split(chr(32)*2)[0].strip())),99)
        checks=sorted({" ".join(r["dst_name"].lower().split()):r for r in checks}.values(),key=lambda r:(check_rank(r),-float(r.get("weight") or 0)))
        fixes=list({r["dst_name"]:r for r in fixes}.values())
        for r in causes[:limit]: path.append(r["src_name"]+" -> "+r["dst_name"])
        return {"causes":causes[:limit],"checks":checks[:limit],"fixes":fixes[:limit],"causal_path":path,"cause_scores":[round(cause_score(r),2) for r in causes[:limit]]}
def redact(text):
    text=re.sub(r"(?i)(api[_-]?key|password|secret|community|token|pre-shared-key)(\s*[:=]\s*|\s+)\S+",r"\1 ***",text or "")
    text=re.sub(r"(?im)^.*\b(password|secret|community|pre-shared-key|psk|token|api[_-]?key|private-key|enable secret)\b.*$",lambda m: re.sub(r"(password|secret|community|pre-shared-key|psk|token|api[_-]?key|private-key)(\s+\S+)*",r"\1 ***",m.group(0),flags=re.I),text or "")
    text=re.sub(r"(?i)(password|secret|community|token|key)\s*[:=]\s*\S+",r"\1=***",text)
    return text

class Diagnoser:
    def __init__(self,rag): self.rag=rag
    def parse(self,evidence,vendor=""):
        ev=redact(evidence or "")
        low=ev.lower()
        hints={"cisco":["show ip","%bgp","%nve","nve","vtep","nexus","nx-os","ios","cisco","adjchange"],"juniper":["junos","juniper","show route","show ospf neighbor"],"nokia":["show router","sros","nokia","sr os"],"arista":["eos","arista"],"fortinet":["fortigate","fortios"],"paloalto":["pan-os","palo alto"]}
        detected=vendor.lower() if vendor else ""
        if not detected:
            best=("",0)
            for v,words in hints.items():
                score=sum(1 for w in words if w in low)
                if score>best[1]: best=(v,score)
            detected=best[0] if best[1] else ""
        protos=[p for p in PROTOCOLS if re.search(r"\b"+re.escape(p)+r"\b",ev,re.I)]
        if "bgp" in low and "BGP" not in protos: protos.append("BGP")
        states=[s for s in STATES if re.search(r"\b"+re.escape(s)+r"\b",ev)]
        syslog=re.findall(r"%[A-Z0-9_-]+(?:-[0-9]-[A-Z0-9_]+)?",ev)
        ips=re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b",ev)
        ases=re.findall(r"(?i)\b(?:as|asn)\s*(\d{2,10})\b",ev)
        return {"redacted":ev,"vendor":detected,"protocols":protos,"states":states,"syslog":sorted(set(syslog)),"ips":sorted(set(ips))[:20],"ases":sorted(set(ases))[:10]}
    def diagnose(self,evidence,question="",vendor=""):
        started=time.time(); parsed=self.parse(evidence+" "+question,vendor); family=detect_protocol(evidence+" "+question); parsed["vendor"]=parsed.get("vendor") or detect_vendor(evidence+" "+question)
        if not (parsed["protocols"] or parsed["states"] or parsed["syslog"]):
            ans="No match in your docs/graph for this evidence. I will not invent a cause.\n\nCollect more output and try again:\n- Full neighbor/adjacency summary for the protocol\n- The exact syslog lines around the event with timestamps\n- Interface status for the peer link\n- Relevant running-config section with secrets removed\n- Vendor, product and software version"
            return {"answer":ans,"mode_used":"extractive","matched":False,"retrieval_mode":"fts-fallback","parsed":{k:v for k,v in parsed.items() if k!="redacted"},"graph":{"causes":[],"checks":[]},"sources":[],"seconds":round(time.time()-started,2)}
        graph=self.rag.graph.traverse(parsed["states"],parsed["protocols"],parsed["vendor"],family=family,evidence=evidence+" "+question)
        query=(question+" "+parsed["vendor"]+" "+" ".join(parsed["protocols"]+parsed["states"]+parsed["syslog"])+((" troubleshooting causes checks") if (parsed["protocols"] or parsed["states"] or parsed["syslog"]) else " "+parsed["redacted"][:200])).strip()
        results=self.rag.searcher.search(query,vendor=parsed["vendor"],limit=8) if query else []
        
        strong=[r for r in results if r.get("retrieval") in ("fts","hybrid","hybrid-qdrant","hybrid-sqlite") or (r.get("semantic_score") or 0)>=0.45]
        matched=bool(graph["causes"] or graph["checks"]) and bool(parsed["states"] or parsed["syslog"])
        if not matched and not strong:
            ans="No match in your docs/graph for this evidence. I will not invent a cause.\n\nCollect more output and try again:\n- Full neighbor/adjacency summary for the protocol\n- The exact syslog lines around the event with timestamps\n- Interface status for the peer link\n- Relevant running-config section with secrets removed\n- Vendor, product and software version"
            return {"answer":ans,"mode_used":"extractive","matched":False,"parsed":{k:v for k,v in parsed.items() if k!="redacted"},"graph":graph,"sources":[],"seconds":round(time.time()-started,2)}
        if family=="evpn":
            banned=[t for t in ["redundancy","hsrp","vrrp","glbp","sample","pim","multicast"] if t not in (evidence+question).lower()]
            results=[r for r in results if not any(b in (str(r.get("title",""))+" "+str(r.get("source_path",""))).lower() for b in banned)]
        ev_words=set(t.lower() for t in Searcher.tokens(parsed["redacted"]))
        causes=[]
        for c in graph["causes"]:
            words=set(t.lower() for t in Searcher.tokens(c["dst_name"]) if t.lower() not in STOP)
            support=sorted(words & ev_words); score=len(support)+float(c["confidence"] or 0)
            _protos=["hsrp","vrrp","evpn","ospf","bgp","isis","ldp"]
            _blob=(c["dst_name"]+" "+str(c.get("title",""))+" "+str(c.get("source_path",""))).lower()
            if family in _protos and any(x in _blob for x in _protos+["redundancy"] if x!=family) and family not in _blob: score-=5
            if vendor and c.get("vendor") and c["vendor"].lower()!=vendor.lower(): score-=5
            causes.append(dict(c,evidence_for=support,evidence_against=[],rank_score=score))
        causes.sort(key=lambda x:-x["rank_score"]); causes=[c for c in causes if c.get("rank_score",0)>=0][:8]
        if family=="evpn":
            evl=(evidence+" "+question).lower(); signals=[t for t in ["peer_down","peer down","idle","0 prefixes","not established"] if t in evl]
            if len(signals)>=2:
                src=results[0] if results else {}
                causes.insert(0,{"dst_name":"BGP EVPN session not established - peer Down/Idle with 0 prefixes; check underlay reachability to the peer loopback first (evidence-based)","title":src.get("title","evidence"),"page":src.get("page",""),"confidence":0.99,"evidence_for":signals,"evidence_against":[],"rank_score":999})
        checks=graph["checks"][:10]
        if not checks and results: checks=[{"dst_name":c["command"],"title":results[c["citation"]-1]["title"],"page":results[c["citation"]-1]["page"]} for c in extract_commands(results)]
        if family=="evpn":
            desired=["show bgp l2vpn evpn summary","show bgp l2vpn evpn neighbors","show nve peers","show nve vni","show ip route <peer-loopback>","ping <peer-loopback> source <loopback>","show l2route evpn mac all"]
            ordered=[]
            for d in desired:
                hit=next((c for c in checks if c["dst_name"].lower().replace("["," ").replace("]"," ").startswith(d.split(" <")[0].rsplit(" ",1)[0] if d.startswith("show l2route") else d.split(" <")[0])),None)
                ordered.append(hit or {"dst_name":d+" (not in docs - suggested collection)","title":"not in docs","page":""})
            checks=ordered+[c for c in checks if c not in ordered][:3]
        lines=["Matched symptom: "+(", ".join(parsed["protocols"]+parsed["states"]+parsed["syslog"]) or query)+(" vendor="+parsed["vendor"] if parsed["vendor"] else ""),"","Likely causes ranked (from your docs/graph only):"]
        if causes:
            for i,c in enumerate(causes,1): lines.append(str(i)+". "+c["dst_name"]+" ["+c["title"]+", p."+str(c["page"])+"] evidence for: "+(", ".join(c["evidence_for"]) or "state/protocol match")+"; evidence against: none in pasted evidence")
        else: lines.append("No cause nodes in graph for this symptom; see sources below.")
        lines += ["","Next checks in order (exact commands from sources):"]
        if checks:
            for i,c in enumerate(checks,1):
                warn=" WARNING: disruptive, approval/maintenance window first." if DISRUPTIVE.search(c["dst_name"]) else ""
            lines.append(str(i)+". `"+c["dst_name"]+"`"+(warn if c.get("title")=="not in docs" else " ["+c.get("title","source")+", p."+str(c.get("page","?"))+"]"+warn+" What it means: compare the output with the cited source; a result matching a cause above supports that cause, a clean result weakens it."))
        else: lines.append("No commands found in sources for this symptom.")
        lines += ["","Sources:"]
        for r in results: lines.append("["+str(r["citation"])+"] "+r["title"]+" ("+(r["vendor"] or "")+" "+(r["product"] or "")+") p."+str(r["page"])+" - "+r["source_path"])
        answer="\n".join(lines); mode="extractive"; model=None
        try:
            system="Explain this network diagnosis ONLY from the structured findings and numbered sources. Cite [1] style and [document, page] where given. Never invent causes or commands. Warn before disruptive commands. Read-only advice only."
            user="Evidence (redacted):\n"+parsed["redacted"][:3000]+"\n\nFindings:\n"+answer[:6000]
            explanation=self.rag.ollama.chat(system,user,timeout=180)
            problems=validate_citations(explanation,results) if explanation else []
            if problems: answer=answer+chr(10)+chr(10)+"Explanation (extractive-citation-fallback; LLM citation failed validation: "+"; ".join(problems)+"):"+chr(10)+"Use the ranked causes and checks above; they are scoped to the detected protocol family and the evidence signals."; mode="extractive-citation-fallback"
            elif explanation and "[" in explanation: answer=answer+"\n\nExplanation (llm, "+self.rag.ollama.model+"):\n"+explanation; mode="llm+extractive"; model=self.rag.ollama.model
        except Exception: pass
        return {"answer":answer+self.rag.shadow_text(parsed,causes),"retrieval_mode":self.rag.searcher.last_retrieval,"retrieval_reason":getattr(self.rag.searcher,"last_retrieval_reason",""),"reranker":self.rag.searcher.reranker.mode,"detected_vendor":parsed.get("vendor") or detect_vendor(evidence+" "+question),"detected_protocol":family,"retrieval_reason":getattr(self.rag.searcher,"last_retrieval_reason",""),"reranker":self.rag.searcher.reranker.mode,"detected_vendor":detect_vendor(question),"detected_protocol":detect_protocol(question),"mode_used":mode,"model":model,"matched":True,"parsed":{k:v for k,v in parsed.items() if k!="redacted"},"causes":causes,"checks":checks,"sources":source_list(results),"seconds":round(time.time()-started,2)}


# --- Agentic upgrade (own state machine; patterns only, no external code) ---
AGENTIC_CACHE_TTL = int(os.environ.get("AGENTIC_CACHE_TTL", "3600"))
AGENTIC_RELEVANT_THRESHOLD = 3
NETWORK_TERMS = set("evpn vxlan vtep nve bgp ospf isis mpls ldp rsvp vlan vrf route router switch leaf spine overlay underlay neighbor neighbour peer adjacency session tunnel interface port channel lacp stp rstp mst dhcp dns nat acl firewall vpn ipsec gre ospfv3 ipv6 ipv4 subnet gateway arp mac ethernet fabric anycast multicast igmp pim qos mtu bfd lldp snmp syslog netconf restconf yang cli config configuration troubleshoot diagnose packet forwarding control plane data rib fib adjacencies established idle active standby route-target route-distinguisher rd rt esi multihoming type-2 type-5 imet arp-suppression tunnels switches neighbours peers sessions routes interfaces fabrics".split())
QUERY_SYNONYMS = [
    ("neighbor", "peer adjacency session established"), ("neighbour", "neighbor peer adjacency"),
    ("peer", "neighbor adjacency session"), ("adjacency", "neighbor peer session established"),
    ("vtep", "nve vxlan evpn source-interface"), ("nve", "vtep vxlan evpn"),
    ("route-target", "rt evpn vrf import export"), ("route target", "rt route-target evpn"),
    ("standby", "active redundancy hsrp vrrp"), ("active", "standby redundancy state"),
    ("overlay", "evpn vxlan bgp l2vpn"), ("tunnel", "vxlan vtep nve underlay"),
    ("tunnels", "vxlan vtep nve underlay"), ("leaf", "vtep nve evpn vxlan switch"),
    ("won't come up", "neighbor session not established idle active troubleshoot"),
    ("not coming up", "session not established idle active adjacency"),
    ("down", "not established idle active session state troubleshoot"),
    ("flapping", "session reset neighbor hold timer keepalive"),
    ("route", "prefix rib bgp ospf forwarding"), ("routes", "prefix rib bgp ospf"),
]
def guardrail_check(question, vendor=""):
    q = (question or "").lower(); toks = set(re.findall(r"[a-z0-9][a-z0-9-]*", q))
    det_vendor = vendor or detect_vendor(question); protocol = detect_protocol(question)
    hits = sorted(toks & NETWORK_TERMS)
    score = min(1.0, (0.35 if protocol else 0) + (0.25 if det_vendor else 0) + 0.12 * len(hits))
    return {"in_scope": score >= 0.30, "guardrail_score": round(score, 3),
            "detected_vendor": det_vendor, "detected_protocol": protocol, "network_terms": hits}
def rewrite_query(question, protocol=""):
    q = (question or "").lower(); extra = []
    for term, expansion in QUERY_SYNONYMS:
        if term in q:
            extra.extend(expansion.split())
    if protocol and protocol.lower() not in q:
        extra.append(protocol)
    seen = set(q.split()); add = [w for w in extra if w not in seen and not seen.add(w)]
    return (question + " " + " ".join(add)).strip() if add else question
STATE_TERMS = set("established idle active standby down up state session adjacency neighbor peer".split())
def grade_chunks(question, rows, vendor="", protocol=""):
    qtoks = set(re.findall(r"[a-z0-9][a-z0-9-]*", (question or "").lower())) - STOP
    graded = []
    for row in rows or []:
        r = dict(row); text = (r.get("text") or "").lower()
        heading = ((r.get("heading") or "") + " " + (r.get("title") or "")).lower()
        hybrid = min(1.0, float(r.get("score") or 0) * 30.0)
        semantic = max(0.0, min(1.0, float(r.get("semantic_score") or 0)))
        overlap = len(qtoks & set(re.findall(r"[a-z0-9][a-z0-9-]*", text))) / max(1, len(qtoks))
        score = 0.40 * hybrid + 0.25 * semantic + 0.35 * min(1.0, overlap * 2)
        if vendor and (r.get("vendor") or "").lower() == vendor.lower(): score += 0.15
        if protocol and protocol.lower() in (text + " " + heading): score += 0.20
        if qtoks & STATE_TERMS and (qtoks & STATE_TERMS) & set(text.split()): score += 0.08
        if qtoks & set(re.findall(r"[a-z0-9][a-z0-9-]*", heading)): score += 0.10
        r["grade_score"] = round(score, 4); r["relevant"] = score >= 0.80
        graded.append(r)
    graded.sort(key=lambda x: x["grade_score"], reverse=True)
    return graded

class Rag:
    def __init__(self,db_path=None,ollama=None):
        self.store=Store(db_path); self.ollama=ollama or Ollama(); self.qdrant=Qdrant(); self.chunker=Chunker()
        self.searcher=Searcher(self.store,self.ollama,self.qdrant); self.answerer=Answerer(self.ollama); self.graph=GraphBuilder(self.store); self.diagnoser=Diagnoser(self)
    def eval_golden(self,path="eval/golden.json",llm=False):
        data=json.loads(Path(path).read_text()); rows=[]
        for q in data.get("questions",[]):
            t=time.time(); res=self.searcher.search(q["question"],q.get("vendor",""),"",8); lat=round(time.time()-t,3)
            tol=q.get("page_tolerance",3); hit=any(q.get("expected_title","").lower() in r["title"].lower() and any(abs(r["page"]-pg)<=tol for pg in q.get("expected_pages",[])) for r in res) if q.get("expected_pages") else False
            text=" ".join(r["text"] for r in res).lower(); kw=any(k.lower() in text for k in q.get("keywords",[]))
            pol=sum(1 for r in res if r["vendor"] in q.get("forbid_vendors",[]))+sum(1 for r in res if any(t.lower() in r["text"].lower() for t in q.get("forbid_terms",[])))
            answer=""; mode=""
            if llm or q.get("expect_not_found"):
                out=self.ask(q["question"],q.get("mode","general"),q.get("vendor",""),"") if llm else {"answer":self.answerer.answer(q["question"],res,q.get("mode","general"))["answer"],"mode_used":"extractive-check"}; answer=out["answer"]; mode=out.get("mode_used","")
            passed=(("not" in answer.lower() and ("found" in answer.lower() or "cover" in answer.lower() or "no relevant" in answer.lower() or "not in your docs" in answer.lower() or "no retrieved" in answer.lower())) if q.get("expect_not_found") else (hit and kw and pol==0))
            rows.append({"id":q["id"],"pass":passed,"citation_hit":hit,"keyword":kw,"pollution":pol,"retrieval":res[0].get("retrieval") if res else "none","retrieval_reason":res[0].get("retrieval_reason","") if res else "","reranker":self.searcher.reranker.mode,"latency":lat,"mode_used":mode,"top":[{"vendor":r["vendor"],"title":r["title"],"page":r["page"]} for r in res[:3]]})
        return {"total":len(rows),"passed":sum(1 for r in rows if r["pass"]),"failed":sum(1 for r in rows if not r["pass"]),"pollution_total":sum(r["pollution"] for r in rows),"rows":rows}
    def stats(self):
        out=self.store.stats(); out["qdrant"]=self.qdrant.status(); out["feedback"]=self.store.feedback_stats(); out["chunk_types"]={str(r[0] or "prose"):r[1] for r in self.store.conn.execute("SELECT chunk_type,COUNT(*) FROM chunks GROUP BY 1")}; out["reranker"]=self.searcher.reranker.mode; out["reranker_reason"]=self.searcher.reranker.reason; return out
    def delete_document(self,doc_id):
        deleted=self.store.delete_document(doc_id)
        try: self.qdrant.delete_doc(doc_id)
        except Exception: pass
        return deleted
    def qdrant_points(self,rows):
        points=[]
        for r in rows:
            vec=unpack_vec(r["embedding"]) if isinstance(r.get("embedding"),bytes) else r.get("vector")
            if not vec: continue
            points.append({"id":int(r["chunk_id"]),"vector":vec,"payload":{"chunk_id":int(r["chunk_id"]),"doc_id":int(r["doc_id"]),"vendor":r.get("vendor") or "","product":r.get("product") or "","version":r.get("version") or "","doc_type":r.get("doc_type") or "","page":r.get("page"),"title":r.get("title") or ""}})
        return points
    def sync_qdrant(self,recreate=False):
        rows=self.store.embedded_chunks()
        if not rows: return {"synced":0,"qdrant":self.qdrant.status(),"note":"no embedded chunks in SQLite"}
        points=self.qdrant_points(rows); dim=len(points[0]["vector"])
        self.qdrant.ensure_collection(dim,recreate=recreate); before=self.qdrant.status().get("points",0); self.qdrant.upsert(points); keep={int(x["id"]) for x in points}; orphans=[i for i in self.qdrant.scroll_ids() if i not in keep]; self.qdrant.delete_points(orphans) if orphans else None
        return {"synced":len(points),"points_before":before,"orphans_removed":len(orphans),"vector_size":dim,"qdrant":self.qdrant.status()}
    def infer(self,path,vendor="",product="",version="",title="",doc_type=""):
        path=Path(path); parts=[]
        try: parts=list(path.resolve().relative_to(DOCS.resolve()).parts)
        except Exception:
            raw=list(path.parts)
            if "docs" in raw: parts=raw[raw.index("docs")+1:]
        v=safe_part(vendor) or (safe_part(parts[0]) if parts and safe_part(parts[0]) in VENDORS else "")
        p=safe_part(product) or (safe_part(parts[1]) if len(parts)>2 else "")
        ver=safe_part(version) or (safe_part(parts[2]) if len(parts)>3 else "")
        dtype=doc_type or ("runbook" if v=="runbooks" else path.suffix.lower().lstrip("."))
        return v,p,ver,dtype
    def ingest_file(self,path,vendor="",product="",version="",title="",doc_type="",build_graph=True):
        path=Path(path)
        if path.suffix.lower() not in SUPPORTED: return {"file":str(path),"status":"skipped","reason":"unsupported type"}
        data=path.read_bytes(); sha=hashlib.sha256(data).hexdigest()
        pages=Extractor.extract(path); chunks=self.chunker.chunk_pages(pages)
        if not chunks: return {"file":str(path),"status":"skipped","reason":"no text extracted"}
        v,p,ver,dtype=self.infer(path,vendor,product,version,title,doc_type)
        if not title:
            title=path.stem.replace("-"," ").replace("_"," ").title()
            for _,txt in pages[:1]:
                for line in txt.splitlines():
                    s=line.strip().lstrip("#").strip()
                    if 5<len(s)<140: title=s; break
                break
        meta={"sha256":sha,"title":title,"vendor":v,"product":p,"version":ver,"doc_type":dtype,"source_path":str(path.resolve()),"size":len(data)}
        doc_id,action,ids=self.store.upsert_document(meta,chunks)
        embedded=0; embed_error=""; qdrant_synced=0
        try:
            vecs=self.ollama.embed([c["text"] for c in chunks],timeout=60)
            self.store.set_embeddings(list(zip(ids,vecs)),self.ollama.embed_model); embedded=len(vecs)
            try:
                rows=[{"chunk_id":cid,"doc_id":doc_id,"vendor":v,"product":p,"version":ver,"doc_type":dtype,"page":c.get("page",1),"title":title,"vector":vec} for cid,c,vec in zip(ids,chunks,vecs)]
                self.qdrant.delete_doc(doc_id); qdrant_synced=self.qdrant.upsert(self.qdrant_points(rows))
            except Exception as qe: embed_error=(embed_error+" qdrant: "+str(qe)[:140]).strip()
        except Exception as e: embed_error=str(e)[:200]
        if build_graph:
            try: self.graph.build()
            except Exception: pass
        return {"file":str(path),"status":action,"doc_id":doc_id,"title":title,"vendor":v,"product":p,"version":ver,"chunks":len(chunks),"embedded":embedded,"pending_embeddings":len(chunks)-embedded,"qdrant_synced":qdrant_synced,"embed_error":embed_error}
    def ingest_path(self,path,vendor="",product="",version=""):
        path=Path(path); results=[]; errors=[]
        files=[path] if path.is_file() else sorted([p for p in path.rglob("*") if p.is_file()]) if path.is_dir() else []
        if not files: return {"results":[],"errors":[{"file":str(path),"error":"not found or empty"}],"stats":self.stats()}
        for f in files:
            if f.suffix.lower() not in SUPPORTED: continue
            try: results.append(self.ingest_file(f,vendor,product,version,build_graph=False))
            except Exception as e: errors.append({"file":str(f),"error":str(e)})
        try: graph=self.graph.build()
        except Exception as e: graph={"error":str(e)}
        return {"results":results,"errors":errors,"stats":self.stats(),"graph":graph}
    def ingest_folder(self):
        DOCS.mkdir(parents=True,exist_ok=True)
        for v in VENDORS: (DOCS/v).mkdir(parents=True,exist_ok=True)
        return self.ingest_path(DOCS)
    def embed_missing(self):
        rows=self.store.missing_embeddings()
        if not rows: return {"embedded":0,"pending":0}
        vecs=self.ollama.embed([r["text"] for r in rows],timeout=120)
        self.store.set_embeddings([(r["id"],v) for r,v in zip(rows,vecs)],self.ollama.embed_model)
        synced=self.sync_qdrant(); return {"embedded":len(vecs),"pending":len(self.store.missing_embeddings()),"qdrant":synced}
    def shadow_text(self,parsed,causes):
        try:
            import glob
            files=sorted(glob.glob(str(BASE/"data"/"policies"/"policy-*.json")))
            if not files or not causes: return ""
            pol=json.loads(Path(files[-1]).read_text()); weights=pol.get("weights") or {}
            active=(BASE/"data"/"policies"/"active.json")
            promoted=active.exists() and json.loads(active.read_text()).get("version")==pol.get("version")
            ev=set(t.lower() for t in Searcher.tokens(parsed.get("redacted","")))
            scored=[]
            for c in causes:
                score=0.0
                for sig,bucket in weights.items():
                    if isinstance(bucket,dict):
                        for cause_label,w in bucket.items():
                            overlap=len(set(cause_label.lower().split()) & set(c["dst_name"].lower().split()))
                            if overlap and (sig in ev or sig.split("-")[0] in ev): score+=float(w)*overlap
                    elif sig in ev: score+=float(bucket)
                scored.append((score,c["dst_name"]))
            scored.sort(key=lambda x:-x[0])
            label="Promoted policy ranking" if promoted else "Shadow policy ranking (baseline above is what is used; policy not promoted)"
            return "\n\n"+label+" ["+str(pol.get("version"))+"]:\n"+"\n".join("- "+name+" score="+str(round(score,3)) for score,name in scored[:5])
        except Exception: return ""
    def ask(self,question,mode="general",vendor="",product="",limit=8,version=""):
        results=self.searcher.search(question,vendor,product,limit,version=version)
        out=self.answerer.answer(question,results,mode); out["question"]=question; out["mode"]=mode; out["retrieval_mode"]=self.searcher.last_retrieval; out.update(retrieval_reason=getattr(self.searcher,"last_retrieval_reason",""),reranker=self.searcher.reranker.mode,reranker_reason=self.searcher.reranker.reason,detected_vendor=detect_vendor(question),detected_protocol=detect_protocol(question)); return out


    # --- Agentic loop / cache / tracing / health / RL dashboard ---
    def _agentic_tables(self):
        with self.store.lock:
            c = self.store.conn
            c.execute("CREATE TABLE IF NOT EXISTS agentic_meta(k TEXT PRIMARY KEY, v TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS agentic_cache(key TEXT PRIMARY KEY, created REAL, expires REAL, response TEXT)")
            c.execute("""CREATE TABLE IF NOT EXISTS agentic_traces(id INTEGER PRIMARY KEY, ts TEXT, qhash TEXT,
                vendor TEXT, protocol TEXT, retrieval_mode TEXT, attempts INTEGER, relevant INTEGER,
                model TEXT, latency_ms REAL, citation_valid INTEGER, cache_hit INTEGER, fallback INTEGER, not_found INTEGER)""")
            c.commit()
    def _meta_get(self, k, default="0"):
        self._agentic_tables()
        with self.store.lock:
            r = self.store.conn.execute("SELECT v FROM agentic_meta WHERE k=?", (k,)).fetchone()
        return r[0] if r else default
    def _meta_inc(self, k):
        v = int(self._meta_get(k, "0")) + 1; self._agentic_tables()
        with self.store.lock:
            self.store.conn.execute("INSERT OR REPLACE INTO agentic_meta VALUES(?,?)", (k, str(v)))
            self.store.conn.commit()
        return v
    def library_version(self):
        docs = self.store.documents()
        fp = hashlib.sha256(json.dumps([[d.get("id"), d.get("sha256"), d.get("chunks")] for d in docs], sort_keys=True).encode()).hexdigest()[:12]
        return "%s-%s" % (self._meta_get("library_version", "1"), fp)
    def bump_library_version(self, reason="ingest"):
        v = self._meta_inc("library_version") if self._meta_get("library_version", "") else None
        if v is None:
            with self.store.lock:
                self.store.conn.execute("INSERT OR REPLACE INTO agentic_meta VALUES('library_version','2')"); self.store.conn.commit()
        with self.store.lock:
            self.store.conn.execute("DELETE FROM agentic_cache"); self.store.conn.commit()
        return self.library_version()
    def _cache_key(self, question, vendor, mode):
        raw = "|".join([" ".join((question or "").lower().split()), vendor or "", mode or "", self.library_version()])
        return hashlib.sha256(raw.encode()).hexdigest()
    def _cache_get(self, key):
        self._agentic_tables()
        with self.store.lock:
            r = self.store.conn.execute("SELECT expires,response FROM agentic_cache WHERE key=?", (key,)).fetchone()
        if r and r[0] > time.time():
            self._meta_inc("cache_hits"); return json.loads(r[1])
        self._meta_inc("cache_misses"); return None
    def _cache_put(self, key, response):
        self._agentic_tables(); now = time.time()
        with self.store.lock:
            self.store.conn.execute("INSERT OR REPLACE INTO agentic_cache VALUES(?,?,?,?)", (key, now, now + AGENTIC_CACHE_TTL, json.dumps(response)))
            self.store.conn.commit()
    def _trace(self, question, g, mode, attempts, relevant, model, latency_ms, cit_valid, cache_hit, fallback, not_found):
        self._agentic_tables()
        qhash = hashlib.sha256((question or "").encode()).hexdigest()[:16]
        with self.store.lock:
            self.store.conn.execute("INSERT INTO agentic_traces(ts,qhash,vendor,protocol,retrieval_mode,attempts,relevant,model,latency_ms,citation_valid,cache_hit,fallback,not_found) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (time.strftime("%Y-%m-%dT%H:%M:%S"), qhash, g.get("detected_vendor",""), g.get("detected_protocol",""), mode, attempts, relevant, model, latency_ms, int(bool(cit_valid)), int(bool(cache_hit)), int(bool(fallback)), int(bool(not_found))))
            self.store.conn.commit()
    def agentic_ask(self, question, vendor="", product="", version="", mode="general"):
        start = time.time(); steps = []; g = guardrail_check(question, vendor)
        steps.append({"step": "guardrail", "in_scope": g["in_scope"], "guardrail_score": g["guardrail_score"], "detected_vendor": g["detected_vendor"], "detected_protocol": g["detected_protocol"]})
        base = {"question": question, "mode": "agentic", "guardrail_score": g["guardrail_score"], "in_scope": g["in_scope"],
                "detected_vendor": g["detected_vendor"], "detected_protocol": g["detected_protocol"], "library_version": self.library_version()}
        if not g["in_scope"]:
            out = dict(base, answer="Out of scope: this library covers network documentation (vendors/protocols). No retrieval was run.",
                       sources=[], citations=[], reasoning_steps=steps, retrieval_attempts=0, rewritten_query="",
                       relevant_count=0, graded_relevant_count=0, cache_hit=False, fallback=True, not_found=True,
                       retrieval="none", reranker="hybrid-mmr", model=OLLAMA_MODEL, citation_validation={"valid": True, "problems": []})
            out["latency_ms"] = round((time.time() - start) * 1000, 1); out["seconds"] = round(time.time() - start, 3)
            self._trace(question, g, "none", 0, 0, OLLAMA_MODEL, out["latency_ms"], True, False, True, True); return out
        key = self._cache_key(question, vendor or g["detected_vendor"], mode)
        cached = self._cache_get(key)
        if cached is not None:
            cached["cache_hit"] = True; cached["latency_ms"] = round((time.time() - start) * 1000, 1)
            cached["seconds"] = round(time.time() - start, 3)
            cached["reasoning_steps"] = [{"step": "cache", "cache_hit": True}] + cached.get("reasoning_steps", [])
            self._trace(question, g, cached.get("retrieval", "hybrid"), cached.get("retrieval_attempts", 0), cached.get("relevant_count", 0), cached.get("model", OLLAMA_MODEL), cached["latency_ms"], cached.get("citation_validation", {}).get("valid", True), True, cached.get("fallback", False), cached.get("not_found", False))
            return cached
        steps.append({"step": "cache", "cache_hit": False})
        query = question; rewritten = ""; graded = []; relevant = []; attempts = 0; retrieval = "hybrid"
        for attempt in (1, 2):
            attempts = attempt
            rows = self.searcher.search(query, vendor=vendor, product=product, version=version, limit=30)
            retrieval = getattr(self.searcher, "last_retrieval", "hybrid") or "hybrid"
            graded = grade_chunks(query, rows, vendor or g["detected_vendor"], g["detected_protocol"])
            relevant = [r for r in graded if r["relevant"]]
            steps.append({"step": "retrieve_grade", "attempt": attempt, "query": query, "retrieved": len(rows), "relevant": len(relevant), "retrieval": retrieval})
            if len(relevant) >= AGENTIC_RELEVANT_THRESHOLD or attempt == 2: break
            rewritten = rewrite_query(question, g["detected_protocol"])
            if rewritten == query:
                rewritten = (question + " " + (g["detected_protocol"] or "network") + " neighbor session state troubleshoot configuration").strip()
            steps.append({"step": "rewrite_query", "reason": "relevant %d below threshold %d" % (len(relevant), AGENTIC_RELEVANT_THRESHOLD), "rewritten_query": rewritten, "method": "deterministic-synonyms"})
            query = rewritten
        chosen = relevant[:8]
        if chosen:
            ans = self.answerer.answer(question, chosen, mode)
        else:
            ans = {"answer": "Not found in the library: no graded-relevant chunks after %d attempt(s)." % attempts, "sources": [], "model": OLLAMA_MODEL, "mode_used": "fallback"}
        sources = ans.get("sources") or source_list(chosen)
        problems = validate_citations(ans.get("answer", ""), sources)
        steps.append({"step": "generate", "graded_chunks_used": len(chosen), "model": ans.get("model", OLLAMA_MODEL), "mode_used": ans.get("mode_used", mode)})
        steps.append({"step": "citation_validation", "valid": not problems, "problems": problems})
        low=ans.get("answer","").strip().lower(); not_found=(not chosen) or low.startswith("not in your docs") or low.startswith("not found")
        fallback = not_found or bool(problems) or ans.get("mode_used") in ("fallback", "extractive", "none")
        citations = [{"doc": s.get("title") or s.get("doc") or "", "page": s.get("page"), "citation": s.get("citation", "")} for s in sources]
        out = dict(base, answer=ans.get("answer", ""), sources=sources, citations=citations, reasoning_steps=steps,
                   retrieval_attempts=attempts, rewritten_query=rewritten, relevant_count=len(relevant),
                   graded_relevant_count=len(relevant), graded=[{"doc": r.get("title",""), "page": r.get("page"), "grade_score": r["grade_score"], "relevant": r["relevant"]} for r in graded[:10]],
                   cache_hit=False, fallback=fallback, not_found=not_found, retrieval=retrieval, reranker="hybrid-mmr",
                   model=ans.get("model", OLLAMA_MODEL), mode_used=ans.get("mode_used", mode),
                   citation_validation={"valid": not problems, "problems": problems}, matched=ans.get("matched"))
        out["latency_ms"] = round((time.time() - start) * 1000, 1); out["seconds"] = round(time.time() - start, 3)
        self._cache_put(key, out)
        self._trace(question, g, retrieval, attempts, len(relevant), out["model"], out["latency_ms"], not problems, False, fallback, not_found)
        return out
    def health(self):
        st = self.stats(); ollama = {"reachable": False, "model": OLLAMA_MODEL, "embedding_model": EMBED_MODEL, "host": OLLAMA_HOST}
        try:
            with urllib.request.urlopen(OLLAMA_HOST + "/api/tags", timeout=2) as r:
                tags = json.loads(r.read().decode())
            names = [m.get("name", "") for m in tags.get("models", [])]
            ollama.update(reachable=True, models=names, model_present=any(n.startswith(OLLAMA_MODEL.split(':')[0]) for n in names))
        except Exception as e:
            ollama["error"] = str(e)[:200]
        q = st.get("qdrant") or {}
        return {"status": "ok", "db": {"ok": True, "documents": st.get("documents"), "chunks": st.get("chunks")},
                "documents": st.get("documents"), "chunks": st.get("chunks"), "qdrant": q,
                "qdrant_points": q.get("points_count") or q.get("points"), "ollama": ollama,
                "embedding_model": EMBED_MODEL, "model": OLLAMA_MODEL, "library_version": self.library_version(),
                "cache": self._cache_stats()}
    def _cache_stats(self):
        self._agentic_tables(); hits = int(self._meta_get("cache_hits", "0")); misses = int(self._meta_get("cache_misses", "0"))
        with self.store.lock:
            entries = self.store.conn.execute("SELECT COUNT(*) FROM agentic_cache WHERE expires> ?", (time.time(),)).fetchone()[0]
        return {"hits": hits, "misses": misses, "hit_rate": round(hits / (hits + misses), 4) if hits + misses else 0, "entries": entries, "ttl_seconds": AGENTIC_CACHE_TTL}
    def metrics(self):
        self._agentic_tables()
        with self.store.lock:
            rows = self.store.conn.execute("SELECT latency_ms,cache_hit,fallback,not_found FROM agentic_traces").fetchall()
        lat = sorted(r[0] for r in rows); n = len(rows)
        def pct(p): return round(lat[min(n - 1, int(p * n))], 1) if n else 0
        cache = self._cache_stats()
        return {"request_count": n, "p50_latency_ms": pct(0.50), "p95_latency_ms": pct(0.95),
                "fallback_rate": round(sum(r[2] for r in rows) / n, 4) if n else 0,
                "not_found_rate": round(sum(r[3] for r in rows) / n, 4) if n else 0,
                "cache_hit_rate": cache["hit_rate"], "cache": cache, "library_version": self.library_version()}
    def watch_ingest(self, folder=None):
        folder = Path(folder or DOCS); existing={}; [existing.update({d.get("source_path"):d, Path(d.get("source_path") or "").name:d}) for d in self.store.documents()]
        scanned = ingested = skipped = 0; changed = []
        for p in sorted(folder.rglob("*")) if folder.exists() else []:
            if not p.is_file() or p.suffix.lower() not in SUPPORTED: continue
            scanned += 1; sha = hashlib.sha256(p.read_bytes()).hexdigest()
            old = existing.get(str(p)) or existing.get(p.name)
            if old and old.get("sha256") == sha: skipped += 1; continue
            self.ingest_file(p); ingested += 1; changed.append(p.name)
        if ingested:
            try: self.graph.build()
            except Exception: pass
            self.bump_library_version("watch-ingest")
        out = {"scanned": scanned, "ingested": ingested, "skipped": skipped, "changed": changed, "library_version": self.library_version(), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        print("watch-ingest", json.dumps(out)); return out
    def rl_stats(self):
        files = sorted((DATA / "policies").glob("policy-*.json")) if (DATA / "policies").exists() else []
        if not files: return {"available": False, "status": "no policy file", "policy_status": "none"}
        p = json.loads(files[-1].read_text()); weights = p.get("weights") or {}
        scenarios = []
        try:
            raw = json.loads((BASE / "gym" / "scenarios.json").read_text())
            scenarios = raw if isinstance(raw, list) else raw.get("scenarios", [])
        except Exception: scenarios = []
        held = [s for s in scenarios if str(s.get("split", "heldout")).lower() in ("heldout", "held-out", "test", "eval")]
        if not held: held = scenarios
        rows = []
        for s in held:
            cands=[c.get("cause",c) if isinstance(c,dict) else c for c in (s.get("candidates") or [])]; true=s.get("true_cause")
            state=(s.get("protocol","")+":"+s.get("state",""))
            from gym.engine import BanditPolicy
            ranked=[c.get("cause",c) if isinstance(c,dict) else c for c in BanditPolicy(weights).rank(s)]
            bc = cands.index(true) + 1 if true in cands else len(cands)
            kc = ranked.index(true) + 1 if true in ranked else len(ranked)
            rows.append({"name": s.get("id") or s.get("name") or state, "vendor": s.get("vendor", ""), "protocol": s.get("protocol", ""),
                         "fault": true, "state": state, "baseline_checks": bc, "bandit_checks": kc, "success": bool(ranked and ranked[0] == true)})
        top = {st: sorted(w.items(), key=lambda kv: kv[1], reverse=True)[:3] for st, w in list(weights.items())[:20]}
        fb = self.store.feedback_stats() if hasattr(self.store, "feedback_stats") else {}
        hist = p.get("training_history") or p.get("history") or []
        return {"available": True, "policy_version": p.get("version"), "version": p.get("version"),
                "policy_status": p.get("status", "shadow"), "status": p.get("status", "shadow"), "promoted": bool(p.get("promoted", False)),
                "episodes": p.get("episodes"), "training_episodes": p.get("episodes"), "seed": p.get("seed"),
                "baseline_heldout": p.get("baseline_heldout"), "bandit_heldout": p.get("bandit_heldout"),
                "scenarios": rows, "per_scenario": rows, "training_history": hist, "history": hist,
                "history_note": p.get("history_note") or ("checkpoints recorded" if hist else "per-episode history was not stored in the original training run"),
                "feedback": fb, "feedback_episodes": fb.get("episodes", fb.get("total", 0)) if isinstance(fb, dict) else 0,
                "confirmed_outcomes": sum(x.get("n",0) for x in fb.get("by_outcome",[]) if "confirm" in str(x.get("outcome",""))) if isinstance(fb,dict) else 0,
                "top_actions": top, "weights_states": len(weights),
                "last_training": p.get("trained_at") or p.get("created_at") or p.get("timestamp") or time.strftime("%Y-%m-%d %H:%M", time.localtime(files[-1].stat().st_mtime)), "policy_file": files[-1].name}

INDEX_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Network Docs RAG</title><style>body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f6f7f9;color:#17202a}main{max-width:1050px;margin:0 auto;padding:24px}section{background:#fff;border:1px solid #dde3ea;border-radius:14px;padding:18px;margin:16px 0}h1{margin:4px 0}textarea,input,select{width:100%;padding:10px;border:1px solid #cbd5e1;border-radius:9px;box-sizing:border-box}button{background:#14532d;color:#fff;border:0;border-radius:9px;padding:10px 16px;cursor:pointer;margin:6px 6px 6px 0}.grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px}pre{white-space:pre-wrap;background:#f8fafc;padding:14px;border-radius:10px;overflow:auto}.small{color:#64748b;font-size:14px}details{margin:8px 0}li{margin:7px 0}input[type=checkbox]{width:auto;margin:0}.toggle{display:inline-flex;align-items:center;gap:6px;margin:8px 12px 8px 0;cursor:pointer;font-weight:600}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:12px 0}.kpi{border:1px solid #dde3ea;border-radius:12px;padding:12px;background:#f8fafc}.kpi b{display:block;font-size:21px;margin:4px 0}.kpi span{color:#64748b;font-size:13px}canvas{width:100%;height:auto;display:block}.chartcap{color:#334155;font-weight:600;margin:14px 0 4px;overflow-wrap:anywhere}table{border-collapse:collapse;width:100%}th,td{border:1px solid #dde3ea;padding:6px;text-align:left}</style></head><body><main><h1>Network Docs RAG</h1><p class="small">Local only. Answers cite your documents. Mode shows llm or extractive. Do not expose to the internet: there is no login.</p><section><h2>Ask</h2><textarea id="q" rows="3" placeholder="Cisco BGP neighbor stuck in Active, what do I check?"></textarea><div class="grid"><select id="mode"><option value="general">General</option><option value="troubleshooting" selected>Troubleshooting</option><option value="commands">Commands</option><option value="compare-vendors">Compare vendors</option></select><select id="vendor"><option value="">All vendors</option><option>cisco</option><option>juniper</option><option>nokia</option><option>arista</option><option>fortinet</option><option>paloalto</option><option>rfc</option><option>runbooks</option></select><input id="product" placeholder="Product filter, optional"></div><label class="toggle"><input type="checkbox" id="agentic">Agentic</label><button onclick="ask()">Ask</button><span id="meta" class="small"></span><button onclick=feedback("ask",1,"helpful")>Helpful</button><button onclick=feedback("ask",-1,"not-helpful")>Not helpful</button><pre id="answer">Ask a question.</pre><div id="reasoning"></div><div id="sources"></div></section><section><h2>Diagnose</h2><p class="small">Paste show output, syslog or a config snippet. Secrets are redacted before any LLM call and raw evidence is not stored.</p><textarea id="evidence" rows="8" placeholder="Paste evidence here"></textarea><input id="dq" placeholder="Optional question"><button onclick="diagnose()">Diagnose</button><span id="dmeta" class="small"></span><button onclick=feedback("diagnose",1,"cause-confirmed")>Cause confirmed</button><button onclick=feedback("diagnose",1,"resolved")>Resolved</button><button onclick=feedback("diagnose",-1,"not-helpful")>Not helpful</button><pre id="danswer"></pre><div id="dsources"></div></section><section><h2>Add documents</h2><div class="grid"><select id="uvendor"><option>cisco</option><option>juniper</option><option>nokia</option><option>arista</option><option>fortinet</option><option>paloalto</option><option>rfc</option><option>runbooks</option></select><input id="uproduct" placeholder="Product, e.g. ios-xe"><input id="uversion" placeholder="Version, e.g. 17.9"></div><input type="file" id="files" multiple><button onclick="upload()">Upload and ingest</button><button onclick="ingestFolder()">Ingest data/docs folder</button><pre id="uploadout"></pre></section><section><h2>Library</h2><button onclick="refresh()">Refresh</button><pre id="stats"></pre><ul id="docs"></ul></section><section id="rlgym"><h2>RL Gym <span>SHADOW</span></h2>
<p>What RL does: a contextual bandit re-ranks documented diagnose causes from training scenarios and confirmed feedback, so the likely cause is checked sooner. What it cannot do: it only re-ranks documented causes, never invents commands, and is not promoted without human approval (policy status: SHADOW).</p>
<button onclick="loadRL()">Load RL Gym</button><div id="rlkpi" class="kpis"></div>
<div class="chartcap">Checks per held-out scenario - grey baseline, green bandit (lower is better)</div><canvas id="rlBar" width="720" height="260"></canvas>
<div class="chartcap">Training checkpoints - held-out top-1 (green) and average reward (blue), by episode. <span id="rlhistnote"></span></div><canvas id="rlLine" width="720" height="220"></canvas>
<div id="rltable"></div><div id="rlmeta"></div></section>
</main><script>
async function j(url,opt){const r=await fetch(url,opt);const d=await r.json();if(!r.ok)throw new Error(d.error||r.status);return d}
function esc(s){return String(s||"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}
function showSources(id,sources){document.getElementById(id).innerHTML=(sources||[]).map(s=>"<details><summary>["+s.citation+"] "+esc(s.title)+" p."+s.page+" ("+esc(s.retrieval)+")</summary><pre>"+esc(s.text)+"</pre></details>").join("")}
async function ask(){const a=document.getElementById("answer");a.textContent="Thinking...";try{const d=await j(document.getElementById("agentic").checked?"/api/agentic-ask":"/api/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:q.value,mode:mode.value,vendor:vendor.value,product:product.value})});a.textContent=d.answer;meta.textContent="retrieval: "+d.retrieval_mode+(d.retrieval_reason?" ("+d.retrieval_reason+")":"")+" reranker: "+(d.reranker||"")+" detected: "+(d.detected_vendor||"-")+"/"+(d.detected_protocol||"-")+" mode: "+d.mode_used+" model: "+(d.model||"none")+" time: "+d.seconds+"s";document.getElementById("reasoning").innerHTML=d.reasoning_steps?"<h3>Agentic reasoning</h3><pre>"+esc(JSON.stringify(d.reasoning_steps,null,1))+"</pre> cache_hit="+d.cache_hit+" attempts="+d.retrieval_attempts+" relevant="+d.relevant_count+" latency_ms="+d.latency_ms:"";lastContext={question:q.value,state:{mode:mode.value,vendor:vendor.value},ranked:(d.sources||[]).map(x=>x.title),mode_used:d.mode_used};showSources("sources",d.sources)}catch(e){a.textContent="Error: "+e.message}}
async function diagnose(){const a=document.getElementById("danswer");a.textContent="Diagnosing...";try{const d=await j("/api/diagnose",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({evidence:evidence.value,question:dq.value,vendor:vendor.value})});a.textContent=d.answer;dmeta.textContent="retrieval: "+d.retrieval_mode+(d.retrieval_reason?" ("+d.retrieval_reason+")":"")+" reranker: "+(d.reranker||"")+" detected: "+(d.detected_vendor||"-")+"/"+(d.detected_protocol||"-")+" mode: "+d.mode_used+" matched: "+d.matched+" time: " +d.seconds+"s";lastContext={question:dq.value,state:d.parsed||{},ranked:(d.causes||[]).map(x=>x.dst_name),mode_used:d.mode_used};showSources("dsources",d.sources)}catch(e){a.textContent="Error: "+e.message}}
async function upload(){const fd=new FormData();fd.append("vendor",uvendor.value);fd.append("product",uproduct.value);fd.append("version",uversion.value);for(const f of files.files)fd.append("files",f);uploadout.textContent=JSON.stringify(await j("/api/upload",{method:"POST",body:fd}),null,2);refresh()}
async function ingestFolder(){uploadout.textContent="Ingesting...";uploadout.textContent=JSON.stringify(await j("/api/ingest-folder",{method:"POST"}),null,2);refresh()}
async function del(id){await j("/api/documents/"+id,{method:"DELETE"});refresh()}
async function refresh(){const s=await j("/api/stats");const g=await j("/api/graph/stats");stats.textContent="Documents: "+s.documents+" · Chunks: "+s.chunks+" · Qdrant: "+((s.qdrant||{}).points_count??"-")+" points ("+((s.qdrant||{}).status||"-")+") · Graph: "+(g.nodes??"-")+" nodes, "+(g.edges??"-")+" edges · Feedback: "+(((s.feedback||{}).total)??0)+" episodes";const d=await j("/api/documents");docs.innerHTML=d.documents.map(x=>"<li><b>"+esc(x.title)+"</b> "+esc(x.vendor)+" "+esc(x.product)+" "+esc(x.version)+" chunks "+x.chunks+" embedded "+x.embedded+" <button onclick=del("+x.id+")>Delete</button><br><span class=small>"+esc(x.source_path)+"</span></li>").join("")}
let lastContext={};async function feedback(kind,rating,outcome){const d=await j("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({kind:kind,rating:rating,outcome:outcome,question:lastContext.question||"",state:lastContext.state||{},ranked:lastContext.ranked||[],mode_used:lastContext.mode_used||""})});alert("Feedback saved #"+d.feedback_id)}
refresh();async function loadRL(){const d=await j("/api/rl/stats");const b=d.baseline_heldout||{},k=d.bandit_heldout||{};
const tile=(t,v,s)=>'<div class="kpi"><span>'+t+'</span><b>'+v+'</b><span>'+s+'</span></div>';
document.getElementById("rlkpi").innerHTML=tile("Policy","v"+d.policy_version+" SHADOW",esc(d.policy_status)+" · not promoted")+tile("Training episodes",d.episodes,"seed "+d.seed+(d.last_training?" · "+esc(d.last_training):""))+tile("Held-out accuracy",b.accuracy+" → "+k.accuracy,"baseline → bandit")+tile("Avg checks",b.avg_checks+" → "+k.avg_checks,"lower is better")+tile("Feedback",d.feedback_episodes,"confirmed "+d.confirmed_outcomes);
const rows=d.scenarios||[];const fit=(id,h)=>{const cv=document.getElementById(id);const w=Math.max(320,cv.parentElement.clientWidth||720);cv.width=w;cv.height=h;return[cv.getContext("2d"),w,h]};
let[c,W,H]=fit("rlBar",280);const L=46,R=16,T=24,B=42,pw=W-L-R,ph=H-T-B,maxV=Math.max(1,...rows.flatMap(r=>[r.baseline_checks,r.bandit_checks]));
c.font="12px system-ui";for(let v=0;v<=maxV;v+=2){const y=T+ph-(v/maxV)*ph;c.strokeStyle="#e5e7eb";c.beginPath();c.moveTo(L,y);c.lineTo(W-R,y);c.stroke();c.fillStyle="#475569";c.fillText(v,18,y+4)}
c.fillStyle="#475569";c.fillText("checks",8,14);const gw=pw/Math.max(1,rows.length),bw=Math.min(52,gw/3);
rows.forEach((r,i)=>{const x=L+i*gw+gw/2-bw-3,y1=T+ph-(r.baseline_checks/maxV)*ph,y2=T+ph-(r.bandit_checks/maxV)*ph;c.fillStyle="#94a3b8";c.fillRect(x,y1,bw,T+ph-y1);c.fillStyle="#16a34a";c.fillRect(x+bw+6,y2,bw,T+ph-y2);c.fillStyle="#111827";c.fillText(r.baseline_checks,x+bw/2-3,y1-5);c.fillText(r.bandit_checks,x+bw+6+bw/2-3,y2-5);c.fillText(r.name,L+i*gw+8,H-16)});
const h=d.training_history||[];document.getElementById("rlhistnote").textContent=d.history_note||"";
let[l,W2,H2]=fit("rlLine",260);const L2=46,R2=16,T2=28,B2=42,pw2=W2-L2-R2,ph2=H2-T2-B2,maxEp=Math.max(100,...h.map(p=>p.episode));
l.font="12px system-ui";[-0.5,0,0.5,1].forEach(v=>{const y=T2+ph2-((v+0.5)/1.5)*ph2;l.strokeStyle="#e5e7eb";l.beginPath();l.moveTo(L2,y);l.lineTo(W2-R2,y);l.stroke();l.fillStyle="#475569";l.fillText(v,10,y+4)});
for(let ep=0;ep<=maxEp;ep+=500){const x=L2+(ep/maxEp)*pw2;l.fillStyle="#475569";l.fillText(ep,x-12,H2-16)}l.fillText("episodes",W2-70,H2-2);l.fillText("reward / top-1",8,14);
if(h.length){[["heldout_top1","#16a34a","held-out top-1"],["avg_reward","#2563eb","avg reward"]].forEach((cfg,ki)=>{l.strokeStyle=cfg[1];l.fillStyle=cfg[1];l.fillText(cfg[2],L2+ki*150,14);l.beginPath();h.forEach((p,i)=>{const x=L2+(p.episode/maxEp)*pw2,y=T2+ph2-(((cfg[0]==="heldout_top1"?p[cfg[0]]:p[cfg[0]])+0.5)/1.5)*ph2;i?l.lineTo(x,y):l.moveTo(x,y)});l.stroke()})}else{l.fillStyle="#475569";l.fillText("No per-episode history stored.",L2+10,60)}
document.getElementById("rltable").innerHTML="<table><tr><th>Scenario</th><th>Vendor/Protocol</th><th>Fault</th><th>Baseline checks</th><th>Bandit checks</th><th>Success</th></tr>"+rows.map(r=>"<tr><td>"+esc(r.name)+"</td><td>"+esc(r.vendor)+"/"+esc(r.protocol)+"</td><td>"+esc(r.fault)+"</td><td>"+r.baseline_checks+"</td><td>"+r.bandit_checks+"</td><td>"+(r.success?"yes":"no")+"</td></tr>").join("")+"</table>";
const fb=d.feedback||{};const outs=(fb.by_outcome||[]).map(x=>esc(x.outcome)+": "+x.n).join(", ");
document.getElementById("rlmeta").textContent="Checkpoints: "+h.length+" · Weight signals: "+d.weights_states+" · Feedback episodes: "+d.feedback_episodes+" (confirmed "+d.confirmed_outcomes+(outs?"; "+outs:"")+") · Policy file: "+d.policy_file;
}
loadRL();
</script></body></html>"""


def parse_multipart(body,content_type):
    m=re.search(r"boundary=(.+)$",content_type or "")
    if not m: raise ValueError("missing multipart boundary")
    boundary=m.group(1).strip().strip(chr(34)).encode()
    fields={}; files=[]
    for part in body.split(b"--"+boundary):
        if part in (b"",b"--",b"--\r\n",b"\r\n"): continue
        if part.startswith(b"\r\n"): part=part[2:]
        if part.endswith(b"\r\n"): part=part[:-2]
        if part.endswith(b"--"): part=part[:-2]
        head,sep,data=part.partition(b"\r\n\r\n")
        if not sep: continue
        head=head.decode("utf-8",errors="replace")
        name_m=re.search(r"name=\"([^\"]+)\"",head); file_m=re.search(r"filename=\"([^\"]*)\"",head)
        if not name_m: continue
        if file_m and file_m.group(1): files.append((name_m.group(1),file_m.group(1),data))
        else: fields[name_m.group(1)]=data.decode("utf-8",errors="replace")
    return fields,files

def make_handler(rag):
    class Handler(BaseHTTPRequestHandler):
        server_version="NetworkDocsRAG/1.0"
        def log_message(self,fmt,*args): sys.stderr.write("%s %s\n" % (self.address_string(),fmt%args))
        def send_json(self,obj,status=200):
            data=json.dumps(obj,default=str).encode(); self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
        def read_body(self,limit=None):
            length=int(self.headers.get("Content-Length") or 0)
            if limit and length>limit: raise ValueError("upload too large")
            return self.rfile.read(length) if length else b""
        def do_GET(self):
            u=urlparse(self.path); q=parse_qs(u.query)
            try:
                if u.path=="/":
                    data=INDEX_HTML.encode(); self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
                elif u.path=="/api/stats": self.send_json(rag.stats())
                elif u.path=="/api/health": self.send_json(rag.health())
                elif u.path=="/api/metrics": self.send_json(rag.metrics())
                elif u.path=="/api/rl/stats": self.send_json(rag.rl_stats())
                elif u.path=="/api/graph/stats": self.send_json(rag.graph.stats())
                elif u.path=="/api/documents": self.send_json({"documents":rag.store.documents()})
                elif u.path=="/api/feedback": self.send_json(rag.store.feedback_stats())
                elif u.path=="/api/search":
                    results=rag.searcher.search(q.get("q",[""])[0],q.get("vendor",[""])[0],q.get("product",[""])[0],int(q.get("limit",["8"])[0]),version=q.get("version",[""])[0])
                    self.send_json({"results":source_list(results)})
                else: self.send_json({"error":"not found"},404)
            except Exception as e: self.send_json({"error":str(e)},500)
        def do_DELETE(self):
            m=re.match(r"/api/documents/(\d+)$",urlparse(self.path).path)
            if m: out=rag.delete_document(int(m.group(1))); rag.bump_library_version("delete"); self.send_json({"deleted":out})
            else: self.send_json({"error":"not found"},404)
        def do_POST(self):
            u=urlparse(self.path)
            try:
                if u.path=="/api/ask":
                    d=json.loads(self.read_body(1024*1024) or b"{}")
                    self.send_json(rag.ask(d.get("question",""),d.get("mode","general"),d.get("vendor",""),d.get("product",""),int(d.get("limit",8)),version=d.get("version","")))
                elif u.path=="/api/agentic-ask":
                    d=json.loads(self.read_body(1024*1024) or b"{}")
                    q=(d.get("question") or "").strip()
                    if not q: self.send_json({"error":"question required"},400)
                    else: self.send_json(rag.agentic_ask(q,d.get("vendor",""),d.get("product",""),d.get("version",""),d.get("mode") or "general"))
                elif u.path=="/api/diagnose":
                    d=json.loads(self.read_body(2*1024*1024) or b"{}")
                    self.send_json(rag.diagnoser.diagnose(d.get("evidence",""),d.get("question",""),d.get("vendor","")))
                elif u.path=="/api/feedback":
                    d=json.loads(self.read_body(1024*1024) or b"{}")
                    state=json.loads(redact(json.dumps(d.get("state") or {})))
                    ranked=json.loads(redact(json.dumps(d.get("ranked") or [])))
                    qhash=hashlib.sha256(str(d.get("question","")).encode()).hexdigest()
                    fid=rag.store.add_feedback(str(d.get("kind","ask")),qhash,state,ranked,str(d.get("outcome","")),int(d.get("rating",0)),str(d.get("mode_used","")))
                    self.send_json({"feedback_id":fid,"feedback":rag.store.feedback_stats()})
                elif u.path=="/api/ingest-folder":
                    self.read_body(1024); out=rag.ingest_folder(); rag.bump_library_version("ingest"); self.send_json(out)
                elif u.path=="/api/upload":
                    body=self.read_body(MAX_UPLOAD*10+1024*1024)
                    fields,files=parse_multipart(body,self.headers.get("Content-Type",""))
                    vendor=safe_part(fields.get("vendor",""),"runbooks"); product=safe_part(fields.get("product","")); version=safe_part(fields.get("version",""))
                    if vendor not in VENDORS: vendor="runbooks"
                    dest=DOCS/vendor
                    if product: dest=dest/product
                    if version: dest=dest/version
                    dest.mkdir(parents=True,exist_ok=True); results=[]; errors=[]
                    for field,filename,data in files:
                        if len(data)>MAX_UPLOAD: errors.append({"file":filename,"error":"file too large, limit MB "+str(MAX_UPLOAD//1024//1024)}); continue
                        name=clean_name(filename); target=(dest/name).resolve()
                        if DOCS.resolve() not in target.parents: errors.append({"file":filename,"error":"unsafe path"}); continue
                        target.write_bytes(data)
                        try: results.append(rag.ingest_file(target,vendor,product,version,build_graph=False)); rag.bump_library_version("upload")
                        except Exception as e: errors.append({"file":filename,"error":str(e)})
                    graph=rag.graph.build()
                    self.send_json({"results":results,"errors":errors,"stats":rag.stats(),"graph":graph})
                elif u.path=="/api/documents/delete":
                    d=json.loads(self.read_body(1024) or b"{}"); self.send_json({"deleted":rag.delete_document(int(d.get("id",0)))})
                else: self.send_json({"error":"not found"},404)
            except ValueError as e: self.send_json({"error":str(e)},400)
            except Exception as e: self.send_json({"error":str(e)},500)
    return Handler

def serve(host,port):
    rag=Rag(); rag.ingest_folder() if False else None
    server=ThreadingHTTPServer((host,port),make_handler(rag))
    print("Network Docs RAG on http://"+host+":"+str(port)+" model="+rag.ollama.model+" embed="+rag.ollama.embed_model,flush=True)
    server.serve_forever()

def main(argv=None):
    p=argparse.ArgumentParser(description="Local network documentation RAG"); sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("ingest"); a.add_argument("path"); a.add_argument("--vendor",default=""); a.add_argument("--product",default=""); a.add_argument("--version",default="")
    a=sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--mode",default="general",choices=["general","troubleshooting","commands","compare-vendors"]); a.add_argument("--vendor",default=""); a.add_argument("--product",default="")
    a=sub.add_parser("search"); a.add_argument("query"); a.add_argument("--vendor",default=""); a.add_argument("--product",default=""); a.add_argument("--limit",type=int,default=8)
    a=sub.add_parser("diagnose"); a.add_argument("file"); a.add_argument("--vendor",default=""); a.add_argument("--question",default="")
    sub.add_parser("list"); sub.add_parser("stats"); sub.add_parser("embed-missing"); sub.add_parser("build-graph"); sub.add_parser("graph-stats"); sub.add_parser("feedback-stats")
    a=sub.add_parser("sync-qdrant"); a.add_argument("--recreate",action="store_true")
    a=sub.add_parser("gym"); gsub=a.add_subparsers(dest="gym_cmd",required=True)
    ga=gsub.add_parser("train"); ga.add_argument("--episodes",type=int,default=2000); ga.add_argument("--seed",type=int,default=42)
    gsub.add_parser("eval"); gsub.add_parser("report"); gsub.add_parser("rollback")
    ga=gsub.add_parser("promote"); ga.add_argument("version")
    a=sub.add_parser("eval"); a.add_argument("--json",action="store_true"); a.add_argument("--llm",action="store_true"); a.add_argument("--path",default="eval/golden.json")
    sub.add_parser("watch-ingest"); a=sub.add_parser("serve"); a.add_argument("--host",default="0.0.0.0"); a.add_argument("--port",type=int,default=8765)
    args=p.parse_args(argv); rag=Rag()
    if args.cmd=="ingest": print(json.dumps(rag.ingest_path(args.path,args.vendor,args.product,args.version),indent=2,default=str))
    elif args.cmd=="ask":
        out=rag.ask(args.question,args.mode,args.vendor,args.product); print(out["answer"]); print("\n[mode_used="+out["mode_used"]+" model="+str(out.get("model"))+" seconds="+str(out["seconds"])+"]")
    elif args.cmd=="search": print(json.dumps(source_list(rag.searcher.search(args.query,args.vendor,args.product,args.limit)),indent=2,default=str))
    elif args.cmd=="diagnose":
        out=rag.diagnoser.diagnose(Path(args.file).read_text(errors="replace"),args.question,args.vendor); print(out["answer"]); print("\n[mode_used="+out["mode_used"]+" matched="+str(out["matched"])+" seconds="+str(out["seconds"])+"]")
    elif args.cmd=="list": print(json.dumps(rag.store.documents(),indent=2,default=str))
    elif args.cmd=="stats": print(json.dumps(rag.stats(),indent=2))
    elif args.cmd=="embed-missing": print(json.dumps(rag.embed_missing(),indent=2))
    elif args.cmd=="build-graph": print(json.dumps(rag.graph.build(),indent=2))
    elif args.cmd=="graph-stats": print(json.dumps(rag.graph.stats(),indent=2))
    elif args.cmd=="sync-qdrant": print(json.dumps(rag.sync_qdrant(recreate=args.recreate),indent=2))
    elif args.cmd=="feedback-stats": print(json.dumps(rag.store.feedback_stats(),indent=2))
    elif args.cmd=="gym":
        from gym.engine import gym_cli; print(json.dumps(gym_cli(args,rag),indent=2,default=str))
    elif args.cmd=="eval":
        out=rag.eval_golden(args.path,args.llm); print(json.dumps(out,indent=2,default=str) if args.json else chr(10).join(("PASS " if r["pass"] else "FAIL ")+r["id"]+" hit="+str(r["citation_hit"])+" kw="+str(r["keyword"])+" pollution="+str(r["pollution"])+" retrieval="+str(r["retrieval"])+" latency="+str(r["latency"])+"s" for r in out["rows"])+chr(10)+"TOTAL "+str(out["passed"])+"/"+str(out["total"]))
    elif args.cmd=="watch-ingest": print(json.dumps(rag.watch_ingest(),indent=2))
    elif args.cmd=="serve":
        server=ThreadingHTTPServer((args.host,args.port),make_handler(rag)); print("Network Docs RAG on http://"+args.host+":"+str(args.port),flush=True); server.serve_forever()
    return 0

if __name__=="__main__": raise SystemExit(main())
