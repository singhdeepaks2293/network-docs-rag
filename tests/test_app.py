import os, sys, tempfile, unittest, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app

DEAD=app.Ollama(host="http://127.0.0.1:9",model="none",embed_model="none")
SAMPLE="# Cisco BGP Active\n\nA BGP neighbor stuck in Active means TCP port 179 is blocked by an ACL or the neighbor address is wrong. The syslog %BGP-5-ADJCHANGE appears on state change.\n\nshow ip bgp summary\nshow ip bgp neighbors\n\nFix the neighbor address and allow TCP port 179 through the ACL."

class RagTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.dir=Path(self.tmp.name)
        self.rag=app.Rag(db_path=self.dir/"test.db",ollama=DEAD)
        self.doc=self.dir/"bgp.md"; self.doc.write_text(SAMPLE)
    def tearDown(self): self.tmp.cleanup()
    def test_chunker_pages_and_heading(self):
        chunks=app.Chunker(size=200,overlap=40).chunk_pages([(3,"# Heading One\n\n"+"word "*120)])
        self.assertTrue(chunks); self.assertEqual(chunks[0]["page"],3)
    def test_ingest_dedupe_and_search_phrases(self):
        r1=self.rag.ingest_file(self.doc,vendor="cisco",product="ios-xe")
        r2=self.rag.ingest_file(self.doc,vendor="cisco",product="ios-xe")
        self.assertEqual(r1["status"],"added"); self.assertEqual(r2["status"],"updated")
        self.assertEqual(self.rag.store.stats()["documents"],1)
        self.assertTrue(self.rag.searcher.search("show ip bgp summary"))
        self.assertTrue(self.rag.searcher.search("%BGP-5-ADJCHANGE"))
        self.assertTrue(self.rag.searcher.search("BGP Active",vendor="cisco"))
        self.assertFalse(self.rag.searcher.search("BGP Active",vendor="juniper"))
    def test_ask_extractive_citations(self):
        self.rag.ingest_file(self.doc,vendor="cisco")
        out=self.rag.ask("Cisco BGP neighbor stuck in Active, what do I check?",mode="troubleshooting")
        self.assertEqual(out["mode_used"],"extractive"); self.assertIn("[1]",out["answer"]); self.assertIn("show ip bgp summary",out["answer"])
    def test_ask_unknown_not_in_docs(self):
        self.rag.ingest_file(self.doc,vendor="cisco")
        out=self.rag.ask("How do I bake sourdough bread at home?")
        self.assertIn("Not in your docs",out["answer"])
    def test_html_and_docx_extract(self):
        h=self.dir/"x.html"; h.write_text("<html><script>bad</script><body><h1>OSPF</h1><p>Adjacency Full state</p></body></html>")
        self.assertIn("Adjacency",app.Extractor.extract(h)[0][1])
        d=self.dir/"x.docx"
        xml="<?xml version=\"1.0\"?><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body><w:p><w:r><w:t>BGP Established state</w:t></w:r></w:p></w:body></w:document>"
        with zipfile.ZipFile(d,"w") as z: z.writestr("word/document.xml",xml)
        self.assertIn("Established",app.Extractor.extract(d)[0][1])
    def test_metadata_infer_and_safe_name(self):
        p=app.DOCS/"cisco"/"ios-xe"/"17.9"/"guide.pdf"
        self.assertEqual(self.rag.infer(p)[:3],("cisco","ios-xe","17.9"))
        self.assertEqual(app.clean_name("../../etc/passwd"),"passwd")
    def test_graph_and_diagnose(self):
        self.rag.ingest_file(self.doc,vendor="cisco",product="ios-xe")
        stats=self.rag.graph.build(); self.assertGreater(stats["nodes"],3); self.assertGreater(stats["edges"],3)
        trav=self.rag.graph.traverse(["Active"],["BGP"],"cisco")
        self.assertTrue(trav["causes"] or trav["checks"])
        out=self.rag.diagnoser.diagnose("show ip bgp summary\n10.0.0.2 Active\nneighbor 10.0.0.2 password SECRET123",vendor="cisco")
        self.assertTrue(out["matched"]); self.assertIn("Likely causes",out["answer"]); self.assertNotIn("SECRET123",out["answer"])
        self.assertIn("***",app.redact("password SECRET123"))
    def test_diagnose_unknown_honest(self):
        self.rag.ingest_file(self.doc,vendor="cisco")
        out=self.rag.diagnoser.diagnose("frobnicate xyzzy quux widget")
        self.assertFalse(out["matched"]); self.assertIn("No match",out["answer"])
    def test_multipart_parse(self):
        body=b"--abc\r\nContent-Disposition: form-data; name=\"vendor\"\r\n\r\ncisco\r\n--abc\r\nContent-Disposition: form-data; name=\"files\"; filename=\"a.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--abc--\r\n"
        fields,files=app.parse_multipart(body,"multipart/form-data; boundary=abc")
        self.assertEqual(fields["vendor"],"cisco"); self.assertEqual(files[0][2],b"hello")

    def test_feedback_and_redact_community(self):
        fid=self.rag.store.add_feedback("diagnose","hash",{"vendor":"cisco"},["cause"],"cause-confirmed",1,"extractive")
        self.assertGreater(fid,0); self.assertEqual(self.rag.store.feedback_stats()["total"],1)
        self.assertNotIn("SECRET",app.redact("snmp-server community SECRET RO"))
        self.assertNotIn("SECRET",app.redact("neighbor 10.0.0.2 password SECRET"))
    def test_qdrant_fallback_label(self):
        self.rag.ingest_file(self.doc,vendor="cisco")
        self.rag.searcher.qdrant=app.Qdrant(url="http://127.0.0.1:9")
        results=self.rag.searcher.search("BGP Active")
        self.assertTrue(results); self.assertEqual(self.rag.searcher.last_retrieval,"fts-fallback")
    def test_gym_train_eval(self):
        from gym.engine import train,evaluate,load_scenarios,BanditPolicy
        art=train(episodes=300,seed=7,policies_dir=self.dir/"policies")
        self.assertIn("weights",art); self.assertGreaterEqual(art["bandit_heldout"]["accuracy"],art["baseline_heldout"]["accuracy"])

    def test_vendor_protocol_detection(self):
        self.assertEqual(app.detect_vendor("juniper ospf stuck in 2Way"),"juniper")
        self.assertEqual(app.detect_protocol("juniper ospf stuck in 2Way"),"ospf")
        self.assertEqual(app.detect_vendor("cisco vs juniper"),"")
    def test_juniper_ospf_isolation_no_cisco_bgp(self):
        j=self.dir/"juniper-ospf.md"; j.write_text("# SAMPLE Juniper OSPF adjacency stuck"+chr(10)+chr(10)+"A Juniper OSPF neighbor is stuck in 2-Way and never reaches Full. Check duplicate router IDs, area and timers, and filters.")
        self.rag.ingest_file(j,vendor="juniper"); self.rag.ingest_file(self.doc,vendor="cisco")
        res=self.rag.searcher.search("juniper ospf stuck in 2Way",limit=6)
        self.assertTrue(res); self.assertTrue(all(r["vendor"]=="juniper" for r in res))
        self.assertNotIn("BGP"," ".join(r["text"] for r in res))
        out=self.rag.diagnoser.diagnose("juniper ospf stuck in 2Way")
        self.assertNotIn("BGP",out["answer"])
    def test_chunker_v2_types_and_heading_path(self):
        txt=chr(10).join(["Chapter 1 HSRP","","Configuring HSRP","","standby 1 ip 10.0.0.1","standby 1 preempt","","Table 1 Values","A  B  C","1  2  3","4  5  6"])
        chunks=app.Chunker().chunk_pages([(1,txt)]); types={c["chunk_type"] for c in chunks}
        self.assertIn("command",types); self.assertIn("table",types)
        self.assertTrue(any("Chapter 1 HSRP" in c["heading"] for c in chunks))
    def test_reranker_mmr_and_citation_dedupe(self):
        rows=[{"chunk_id":1,"doc_id":1,"page":1,"vendor":"cisco","product":"","version":"","source_path":"guide.md","title":"Guide","heading":"HSRP","text":"hsrp standby preempt priority active router","score":0.03},{"chunk_id":2,"doc_id":1,"page":1,"vendor":"cisco","product":"","version":"","source_path":"guide.md","title":"Guide","heading":"HSRP","text":"hsrp standby preempt priority active router","score":0.029},{"chunk_id":3,"doc_id":1,"page":2,"vendor":"cisco","product":"","version":"","source_path":"guide.md","title":"Guide","heading":"Timers","text":"hsrp hello hold timers standby","score":0.028}]
        out=app.Reranker().rerank("hsrp standby preempt",rows,2,"cisco","hsrp")
        self.assertEqual(out[0]["reranker"],"hybrid-mmr"); self.assertNotEqual(out[0]["page"],out[1]["page"])
        ans=self.rag.answerer.answer("hsrp standby",[dict(rows[0],citation=1),dict(rows[1],citation=2)],"general")
        self.assertEqual(len(ans["sources"]),1)
    def test_extractive_filters_sample_titles(self):
        rows=[{"doc_id":1,"page":1,"vendor":"juniper","title":"SAMPLE Juniper OSPF adjacency stuck","heading":"","citation":1,"product":"","version":"","source_path":"sample.md","text":"SAMPLE Juniper OSPF adjacency stuck"+chr(10)+"SAMPLE note, original generic text."+chr(10)+"A Juniper OSPF neighbor stuck in 2-Way may have duplicate router IDs or mismatched timers."}]
        out=self.rag.answerer.extractive("juniper ospf stuck in 2Way",rows,"troubleshooting")
        self.assertNotIn("- SAMPLE",out); self.assertIn("duplicate router",out)
    def test_golden_eval_file(self):
        import json; data=json.load(open("eval/golden.json")); self.assertGreaterEqual(len(data["questions"]),15)

    def test_evpn_diagnose_prioritization(self):
        self.assertEqual(app.detect_protocol("EVPN MAC not learning on remote VTEP show nve peers l2vpn"),"evpn")
        self.rag.ingest_file(self.doc,vendor="cisco")
        r=self.dir/"redundancy.md"; r.write_text("# Redundancy HSRP\nMaster Advertisement interval is 1000 msec, expires in 3 seconds. HSRP standby Down state.\nshow standby")
        self.rag.ingest_file(r,vendor="cisco",product="catalyst")
        e=self.dir/"evpn.md"; e.write_text("# Configuring VXLAN BGP EVPN\nBGP EVPN session must be Established for MAC learning over VXLAN. NVE peer Down means remote VTEP MAC routes are not learned.\nshow nve vni\nshow l2route evpn mac all")
        self.rag.ingest_file(e,vendor="cisco",product="nexus")
        self.rag.graph.build()
        ev="show nve peers peer 10.10.10.2 Down\nshow bgp l2vpn evpn summary neighbor Idle, 0 prefixes\nshow nve vni 10010 Up\n%NVE-3-PEER_DOWN BGP EVPN session not established"
        out=self.rag.diagnoser.diagnose(ev,"EVPN MAC not learning on remote VTEP, what do I check?")
        self.assertEqual(out["detected_protocol"],"evpn"); self.assertEqual(out["detected_vendor"],"cisco")
        top=out["causes"][0]["dst_name"].lower(); self.assertIn("bgp evpn session not established",top); self.assertIn("underlay",top)
        blob=" ".join(c["dst_name"] for c in out["causes"])+" "+" ".join(c["dst_name"] for c in out["checks"])
        for bad in ["Redundancy","SAMPLE","PIM","multicast","Master Advertisement"]: self.assertNotIn(bad,blob)
    def test_fake_page_citation_rejected(self):
        src=[{"citation":1,"page":3,"title":"BGP EVPN VXLAN Overview","source_path":"cisco/overview.pdf"}]
        problems=app.validate_citations("Master interval [1] Overview p.190 fake.pdf",src)
        self.assertTrue(any("p.190" in x for x in problems)); self.assertTrue(any("fake.pdf" in x for x in problems))
        self.rag.ingest_file(self.doc,vendor="cisco")
        self.rag.ollama.chat=lambda *a,**k: "Invented parameter [1] Overview p.190"
        out=self.rag.ask("Cisco BGP neighbor stuck in Active, what do I check?",mode="troubleshooting")
        self.assertEqual(out["mode_used"],"extractive-citation-fallback"); self.assertNotIn("p.190",out["answer"])
if __name__=="__main__": unittest.main()
class AgenticTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.dir=Path(self.tmp.name)
        self.rag=app.Rag(db_path=self.dir/"t.db",ollama=DEAD); self.doc=self.dir/"bgp.md"; self.doc.write_text(SAMPLE)
        self.rag.ingest_file(self.doc,vendor="cisco")
    def tearDown(self): self.tmp.cleanup()
    def test_guardrail_out_of_scope(self):
        out=self.rag.agentic_ask("How do I bake sourdough bread at home?")
        self.assertFalse(out["in_scope"]); self.assertEqual(out["retrieval_attempts"],0); self.assertIn("Out of scope",out["answer"])
    def test_grading_drops_weak(self):
        rows=[{"text":"EVPN VXLAN VTEP neighbor session established","title":"EVPN","heading":"EVPN","vendor":"cisco","score":0.03,"semantic_score":0.9},{"text":"cooking pasta tomato","title":"Food","heading":"","vendor":"","score":0.001,"semantic_score":0.0}]
        g=app.grade_chunks("EVPN VXLAN neighbor session",rows,"cisco","EVPN")
        self.assertTrue(g[0]["relevant"]); self.assertFalse(g[-1]["relevant"])
    def test_rewrite_triggers_on_weak(self):
        out=self.rag.agentic_ask("why won't my overlay tunnels come up between leaf switches")
        self.assertEqual(out["retrieval_attempts"],2); self.assertIn("vxlan",out["rewritten_query"].lower())
    def test_agentic_fields_cache_and_invalidation(self):
        q="Why is the BGP neighbor session Active not Established?"
        a=self.rag.agentic_ask(q); b=self.rag.agentic_ask(q)
        for k in ("reasoning_steps","guardrail_score","retrieval_attempts","rewritten_query","relevant_count","cache_hit","latency_ms","citations","retrieval","reranker","model"): self.assertIn(k,a)
        self.assertFalse(a["cache_hit"]); self.assertTrue(b["cache_hit"])
        self.rag.bump_library_version("test"); c=self.rag.agentic_ask(q); self.assertFalse(c["cache_hit"])
    def test_health_metrics_shape(self):
        self.rag.agentic_ask("BGP neighbor Active session")
        h=self.rag.health(); m=self.rag.metrics()
        for k in ("db","qdrant","ollama","embedding_model","documents","chunks"): self.assertIn(k,h)
        for k in ("request_count","p50_latency_ms","p95_latency_ms","fallback_rate","cache_hit_rate","not_found_rate"): self.assertIn(k,m)
        self.assertGreaterEqual(m["request_count"],1)
    def test_rl_stats_and_ui(self):
        import json as _json; pol=_json.loads((app.DATA/"policies"/"policy-v1.json").read_text())
        d=self.rag.rl_stats()
        self.assertEqual(d["policy_version"],pol["version"]); self.assertEqual(d["episodes"],pol["episodes"])
        self.assertEqual(d["baseline_heldout"],pol["baseline_heldout"]); self.assertEqual(d["policy_status"],"shadow")
        self.assertTrue(d["scenarios"]); self.assertIn("rlBar",app.INDEX_HTML); self.assertIn("SHADOW",app.INDEX_HTML); self.assertIn("agentic",app.INDEX_HTML)
    def test_watch_ingest_hash_skip(self):
        folder=self.dir/"docs"; folder.mkdir(); (folder/"other.md").write_text(SAMPLE+" Extra BGP neighbor note.")
        a=self.rag.watch_ingest(folder); b=self.rag.watch_ingest(folder)
        self.assertEqual(a["ingested"],1); self.assertEqual(b["skipped"],1); self.assertEqual(b["ingested"],0)
