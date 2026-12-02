import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from kernels.hy4_prefill_cuda.reuse_geometry import batches, compact_map, maximum_context
from kernels.hy4_prefill_cuda.reuse_gate import authenticate, control, operations
from kernels.hy4_prefill_cuda.reuse_pack import signatures


class ReusePrefillContract(unittest.TestCase):
    def test_maximum_context_and_distinct_selected_groups(self):
        shapes = maximum_context()
        self.assertEqual((shapes["32"]["capacity"], shapes["32"]["union"]), (65536,65440))
        self.assertEqual((shapes["32"]["expanded_bytes"],shapes["32"]["map_bytes"]), (56*2**20,524292))
        self.assertEqual((shapes["64"]["union"],shapes["64"]["heads_per_stripe"]), (543,64))

    def test_dense_cut_and_tail_use_the_full_query_and_head_stride(self):
        rows, heads, past = 36, 32, 2045
        data = {"q":np.empty((rows,heads,256),"u2"), "kv":range(past+rows)}
        fields = ("q","gate","old","pages","staged","selected","w","sinks","map","expanded","page_stride")
        p = {key:i+1 for i,key in enumerate(fields)}
        obs = list(operations(data,p))
        self.assertEqual([op[2][3:5] for _,_,op in obs if op[0]=="hy4_reuse_positions"],[(0,32),(32,4)])
        for geo,h0,(symbol,grid,args) in obs:
            first,count,cap,stride,batch = geo
            self.assertEqual(len(args),len(signatures(False)[symbol].split()))
            if symbol == "hy4_reuse_project":
                self.assertEqual(grid,((cap+15)//16,min(heads-h0,batch),7))
                self.assertEqual(args[-5:],(past,past+rows,p["page_stride"],cap,h0))
            elif symbol == "hy4_reuse_consume":
                self.assertEqual(grid,(count,min(heads-h0,batch),1))
                self.assertEqual(args[8:],(p["q"],past,past+rows,p["page_stride"],cap,stride,first,h0,heads))
                self.assertEqual(args[0],p["q"])
        old, grid, args = control(data,p)
        self.assertEqual((old,grid,args[0],args[8]),("hy4_prefill_dsa",(3,32,1),p["q"],p["q"]))
        self.assertEqual(list(batches(0,36,64)),[(0,32,32,32,64),(32,4,36,36,64)])

    def test_truncated_groups_and_corrupted_images_are_rejected(self):
        with self.assertRaises(ValueError):
            compact_map(2048,0,1,2048,2048,np.zeros((1,512),"i4"))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            expected = hashlib.sha256(b"release").hexdigest()
            manifest = json.dumps({"kernels":[{"cubin":"k.cubin","sha256":expected}]}).encode()
            (root/"manifest.json").write_bytes(manifest)
            (root/"k.cubin").write_bytes(b"release")
            pin = hashlib.sha256(manifest).hexdigest()
            authenticate(root,pin,expected)
            (root/"k.cubin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"incorrect cubin"):
                authenticate(root,pin,expected)
