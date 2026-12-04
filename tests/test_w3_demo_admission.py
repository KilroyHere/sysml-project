import hashlib
import sys
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"/"w3_router"))
from w3trace.admission import Retention


class DemoAdmissionTest(unittest.TestCase):
    def test_frequency_swap_and_shared_physical_reference(self):
        tokens = {"abc":list(range(32)), "abd":list(range(16))+list(range(80,96))}
        layout = {"h|"+"|".join(k):{"blocks":[1,i+2],
                  "digest":hashlib.sha256(array("I",v).tobytes()).hexdigest()}
                  for i,(k,v) in enumerate(tokens.items())}
        for mode in ("admission","substitute"):
            policy=Retention(layout,2,mode)
            blocks={i:SimpleNamespace(block_hash=i,is_null=False,ref_cnt=1) for i in range(1,4)}
            class Pool:
                def touch(self,bs):
                    for b in bs:b.ref_cnt+=1
                def free_blocks(self,bs):
                    for b in bs:b.ref_cnt-=1
            def choose(tid,group):
                ranked=list(group)+list(set("abcd")-set(group))
                return policy.select(tid,"h",list(group),ranked,[.8,.7,.6,.57])
            def finish(tid,choice):
                group=choice["served"].replace("h|","").replace("|","")
                seq=layout[choice["served"]]["blocks"]
                manager=SimpleNamespace(block_pool=Pool(),get_blocks=lambda _:SimpleNamespace(blocks=([blocks[i] for i in seq],)))
                req=SimpleNamespace(prompt_token_ids=tokens[group],num_computed_tokens=32,request_id=tid)
                policy.finish(tid,req,manager,lambda *a,**kw:None)
            for i in range(2):
                finish(str(i),choose(str(i),"abc"))
            first=choose("2","abd")
            self.assertEqual(first["served"],"h|a|b|c" if mode=="substitute" else "h|a|b|d")
            finish("2",first)
            finish("3",choose("3","abd"))
            self.assertEqual(set(policy.resident),{"h|a|b|c"})
            finish("4",choose("4","abd"))
            self.assertEqual(set(policy.resident),{"h|a|b|d"})
            self.assertEqual([b.ref_cnt for b in blocks.values()],[2,1,2])
            self.assertEqual(policy.counts,{"h|a|b|c":2,"h|a|b|d":3})


if __name__=="__main__":
    unittest.main()
