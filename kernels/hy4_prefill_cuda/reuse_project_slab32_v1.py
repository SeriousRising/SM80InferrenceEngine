"""Isolate K-slab staging from arithmetic and the 16-position CTA geometry."""
import ctypes as C
from functools import partial
from pathlib import Path
import tempfile

import numpy as np

from .reuse_project32_v1 import (
    CONTROL, CHANNELS, MIN_CAPACITY, W16, Host as PreviousHost,
    authenticate as authenticate_projection, build as build_projection,
    cpu as replay, pack_manifest,
)
from .reuse_project32_v1_device import Variant, raw_words
from .reuse_gate import prepare

SYMBOL = "hy4_reuse_project_slab32_v1"
PACK = "prefill_reuse_project_slab32_v1"
IMAGE = "e08cce069daccb4a74d62b9c7a608af8e3f65fdc5e064646243cdffc0a1a735a"
MANIFEST = "8d76a658d42db0397d7063c2b1d0825bc6173c06535ac86c7527e2aa6daa73c9"
manifest_for = partial(pack_manifest,symbol=SYMBOL,stem="project-slab32-v1",tile=W16)
authenticate = partial(authenticate_projection,image_pin=IMAGE,manifest_pin=MANIFEST,manifest_for=manifest_for)
build = partial(build_projection,symbol=SYMBOL,source=Path(__file__).with_suffix(".cu"),
                manifest_for=manifest_for,image_pin=IMAGE,manifest_pin=MANIFEST)


def projection_op(op):
    symbol, grid, args = op
    if symbol == CONTROL and args[-2] >= MIN_CAPACITY:
        return SYMBOL, grid, args
    return op


SLAB32 = Variant("slab32",SYMBOL,IMAGE,MANIFEST,authenticate,projection_op,False)

PAST, CONTEXT, CAPACITY = 64, 132, 101
SLOTS = np.r_[0:32,63:98].astype("i4")
CLASSES = ("product_underflow","product_overflow","paired_k_across_slabs","bf16_tie_even",
           "bf16_tie_odd","bf16_subnormal_tie","signed_zero","last_slab")
PATTERNS = (
    {0:0x1a00,1:0x1e00,3:0x1a00},
    {5:0x3f80,4:0x4000},
    {28:0x3f80,30:0x3f80,31:0x3f80,33:0x3f80},
    {7:0x3f80,6:0x3b80},
    {7:0x3f81,6:0x3b80},
    {9:0x3f00,11:0x3f80},
    {13:0x3f80},
    {510:0x3f80,511:0x3f80},
)
EXPECTED = np.array([1,0x7f80,0x4000,0x3f80,0x3f82,2,0,0xbf7f],"u2")


def probe_inputs():
    kv = np.zeros((CONTEXT,576),"u2")
    # In order: 2^-74, 2^-67, -2^-75, -max, max, 1, 1, min, min, -0,
    #           2^24, 1, -2^24, 1, -1, 2^-8.
    latent = {0:0x1a80,1:0x1e00,3:0x9a00,5:0xff7f,4:0x7f7f,7:0x3f80,6:0x3f80,
              9:1,11:1,13:0x8000,28:0x4b80,30:0x3f80,31:0xcb80,33:0x3f80,510:0xbf80,511:0x3b80}
    for k, word in latent.items():
        kv[:,k] = word
        kv[1::2,k] ^= 0x8000
    w = np.zeros((2,CHANNELS,512),"u2")
    for d, pattern in enumerate(PATTERNS):
        for k, word in pattern.items():
            w[1,d::len(CLASSES),k] = word
    expected = np.tile(EXPECTED,(len(SLOTS),CHANNELS//len(CLASSES)))
    flip = (SLOTS & 1).astype(bool)
    expected[flip] ^= np.where(expected[flip] != 0,np.uint16(0x8000),np.uint16(0))
    return kv, w, expected


class Host(PreviousHost):
    def __init__(self, tmp):
        super().__init__(tmp,Path(__file__).with_name("reuse_project_slab32_v1_host.cpp"))
        self.fused = self.project_lib.fused_projection_word
        self.fused.argtypes = [C.c_void_p]*2
        self.fused.restype = C.c_uint16


def host_probe():
    kv, weights, expected = probe_inputs()
    x, w = kv[SLOTS], weights[1:]
    wt = np.ascontiguousarray(w.reshape(-1,512).T)
    reference = np.empty_like(expected)
    candidate = np.full((CAPACITY,CHANNELS),0xffff,"u2")
    with tempfile.TemporaryDirectory() as tmp:
        host = Host(tmp)
        host.lib.project_compact(CONTEXT,len(SLOTS),1,*(a.ctypes.data for a in (x,w,wt,reference)))
        host.project(len(SLOTS),1,x,wt,candidate)
        counterexamples = {}
        for d, fused_expected in enumerate((0,0x7f7f)):
            fused = host.fused(x[0].ctypes.data,w[0,d].ctypes.data)
            separate = int(expected[0,d])
            counterexamples[CLASSES[d]] = dict(separate_bf16=separate,fused_bf16=fused,
                                              passed=fused==fused_expected and fused!=separate)
    checks = dict(control=raw_words(reference,expected),candidate=raw_words(candidate[:len(SLOTS)],expected),
                  tail=raw_words(candidate[len(SLOTS):],np.full_like(candidate[len(SLOTS):],0xffff)))
    return dict(passed=all(v["passed"] for v in (*checks.values(),*counterexamples.values())),
                classes=CLASSES,checks=checks,fma_counterexamples=counterexamples)


def cpu(bundle, dense, selected):
    adversarial = host_probe()
    result = replay(bundle,dense,selected,host_for=Host,candidate=SLAB32.label,candidate_uses_wide_ctas=False)
    result.update(adversarial=adversarial,passed=result["passed"] and adversarial["passed"])
    return result


def device_probe(dev, functions):
    kv, w, expected = probe_inputs()
    page = dev.write(np.array([2],"i4"),"i4")
    map_words = np.full(1+CAPACITY,-1,"i4")
    map_words[0],map_words[1:1+len(SLOTS)] = len(SLOTS),SLOTS
    output = dev.empty((CAPACITY,CHANNELS),"u2")
    common = (dev.write(w,"u2"),dev.write(map_words,"i4"),output,PAST,CONTEXT,64,CAPACITY,1)
    checks = {}
    for label in ("finite","nonfinite"):
        if label == "nonfinite":
            # Compare the sealed device result directly for exact NaN words.
            kv[:,19] = np.resize(np.array([0x7f80,0xff80,0x7fc1,0xffc1],"u2"),CONTEXT)
            w[1,::2,19] = 0x3f80
            common = (dev.write(w,"u2"),*common[1:])
        history = np.zeros((3*64,576),"u2")
        history[2*64:] = kv[:PAST]
        args = (dev.write(history,"u2"),page,dev.write(kv[PAST:],"u2"),*common)
        got = {}
        for symbol in (CONTROL,SYMBOL):
            dev.driver.check(dev.lib.cuMemsetD8_v2(output,255,CAPACITY*CHANNELS*2))
            prepare(dev,functions,(symbol,((CAPACITY+15)//16,1,7),args))()
            got[symbol] = dev.read(output,(CAPACITY,CHANNELS),"u2")
            tail = got[symbol][len(SLOTS):]
            checks[f"{label}_{symbol}_tail"] = raw_words(tail,np.full_like(tail,0xffff))
            if label == "finite":
                checks[f"{label}_{symbol}_fixed"] = raw_words(got[symbol][:len(SLOTS)],expected)
        checks[f"{label}_matched"] = raw_words(got[SYMBOL],got[CONTROL])
    return dict(passed=all(c["passed"] for c in checks.values()),classes=CLASSES,checks=checks)
