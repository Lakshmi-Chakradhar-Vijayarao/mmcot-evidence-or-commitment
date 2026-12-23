"""CPU test for phase12_mm.run with a tiny multimodal T5 on a ScienceQA subset (transformers 4.30 env):
completes end to end for each arm, writes weights and every condition file.
Run: python tests/test_phase12_mm.py <mm-cot repo> <problems.json> <pid_splits.json> <base rationales json>"""
import json, os, sys, tempfile
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, PJ, SJ, GJ = sys.argv[1:5]
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
import mmcot_mismatch as M, phase12 as P12, phase12_mm as PM
from model import T5ForMultimodalGeneration
from transformers import T5Config


class Tok:
    pad_token_id = 0
    @classmethod
    def from_pretrained(cls, _): return cls()
    def __call__(self, xs, max_length, truncation, padding, return_tensors):
        ids = [[3 + (ord(c) % 90) for c in x][:min(max_length, 48)] + [1] for x in xs]
        L = max(map(len, ids)); t = torch.tensor([r + [0] * (L - len(r)) for r in ids])
        return type("E", (), {"input_ids": t, "attention_mask": (t != 0).long()})()


class T5:
    @staticmethod
    def from_pretrained(_, patch_size):
        cfg = T5Config(vocab_size=100, d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=4, decoder_start_token_id=0)
        return T5ForMultimodalGeneration(cfg, patch_size=patch_size)


P = json.load(open(PJ)); S = json.load(open(SJ))
M.add_captions(P, json.load(open(os.path.join(REPO, "data", "instruct_captions.json")))["captions"])
te = S["test"]; gen = dict(zip(te, json.load(open(GJ))["preds"]))
tr, va = S["train"][:24], S["val"][:8]
nm = {q: str(i) for i, q in enumerate(tr + va + te)}
feats = torch.randn(len(nm), 145, 1024) * 0.01
orig_all = P12.all_conditions
P12.all_conditions = lambda P_, t, g, seed=0: (lambda r: ({k: dict(list(v.items())[:4]) for k, v in r[0].items()}, *r[1:]))(orig_all(P_, t, g, seed))
C = dict(P=P, tr=tr, va=va, te=te[:10], feats=feats, name_map=nm, gen_val={q: gen[te[0]] for q in va}, gen_test=gen, T5=T5, Tok=Tok)
for arm in ("keep", "remove", "corrupt"):
    with tempfile.TemporaryDirectory() as out:
        PM.run(arm, 0, C, out, epochs=2, device="cpu", score_bs=8)
        f = set(os.listdir(out))
        need = {f"p12mm_{arm}_s0_{n}" for n in ("weights_fp16.pt", "test.json", "train_stats.json")} | \
               {f"p12mm_{arm}_s0_ri_{c}.json" for c in P12.NEW_CONDS + ["ORIG", "E+T_TEXT_OTHER", "PERM"]}
        assert need <= f, need - f
        print(arm, "ok:", len(f), "files", json.load(open(os.path.join(out, f"p12mm_{arm}_s0_train_stats.json"))))
print("ALL PASS")
