import tempfile,unittest
from pathlib import Path
import app
DEAD=app.Ollama(host="http://127.0.0.1:9",model="none",embed_model="none")
class Round2RetrievalTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.dir=Path(self.tmp.name);self.rag=app.Rag(db_path=self.dir/"t.db",ollama=DEAD)
 def tearDown(self): self.tmp.cleanup()
 def test_exact_show_nve_peers_top_contains_phrase(self):
  d=self.dir/"vxlan.md";d.write_text("# VXLAN\n"+"generic vxlan peer vtep overlay text "*30+"\nshow nve peers\nPeer state up.\n")
  g=self.dir/"generic.md";g.write_text("# Generic\n"+"vxlan peer vtep overlay nve peers show "*40)
  self.rag.ingest_file(g,vendor="cisco");self.rag.ingest_file(d,vendor="cisco")
  res=self.rag.searcher.search("show nve peers",limit=5)
  self.assertTrue(res);self.assertIn("show nve peers",(res[0].get("heading","")+" "+res[0].get("text","")).lower())
 def test_juniper_ospf_drother_causes_no_sample_pollution(self):
  d=self.dir/"ospf.md";d.write_text("# OSPF\nOSPF neighbor adjacency Full DR BDR broadcast network. "*20)
  self.rag.ingest_file(d,vendor="juniper")
  out=self.rag.diagnoser.diagnose("Juniper OSPF neighbor stuck in DROther","Why stuck?","juniper")
  causes=out.get("causes") or out.get("graph_causes") or []
  text=str(out).lower()
  self.assertIn("drother",text);self.assertIn("2-way",text);self.assertNotIn("sample",str(out.get("sources")).lower())
  self.assertTrue(causes or "normal drother" in text)
if __name__=="__main__": unittest.main()
