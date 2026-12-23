"""CPU dry run of phase10.run end to end with a tiny model on a ScienceQA subset: one uninterrupted session versus a
chain of short sessions, where each session starts from an empty OUT with only the previous session's OUT mounted as
input (as on Kaggle). Final best epoch, validation history and test probabilities must match.
Run: python tests/test_phase10_dryrun.py <mm-cot repo dir> <problems.json> <pid_splits.json>"""
import json, os, sys, tempfile
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, PJ, SJ = sys.argv[1:4]
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
import phase10 as P10, mmcot_mismatch as M
from model import T5ForMultimodalGeneration
from transformers import T5Config


class Tok:
    pad_token_id = 0
    @classmethod
    def from_pretrained(cls, _): return cls()
    def __call__(self, xs, max_length, truncation, padding, return_tensors):
        ids = [[3 + (ord(c) % 90) for c in x][:min(max_length, 64)] + [1] for x in xs]
        L = max(map(len, ids)); t = torch.tensor([r + [0] * (L - len(r)) for r in ids])
        return type("E", (), {"input_ids": t, "attention_mask": (t != 0).long()})()


class T5:
    @staticmethod
    def from_pretrained(_, patch_size):
        cfg = T5Config(vocab_size=100, d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=4, decoder_start_token_id=0)
        return T5ForMultimodalGeneration(cfg, patch_size=patch_size)       # seeded by phase10.run's manual_seed


P = json.load(open(PJ)); S = json.load(open(SJ))
M.add_captions(P, json.load(open(os.path.join(REPO, "data", "instruct_captions.json")))["captions"])
tr, va, te = S["train"][:40], S["val"][:12], S["test"][:12]
nm = {q: i for i, q in enumerate(tr + va + te)}
feats = torch.randn(len(nm), 145, 1024) * 0.01
C = dict(P=P, tr=tr, va=va, te=te, feats=feats, name_map={q: str(i) for q, i in nm.items()}, T5=T5, Tok=Tok)
P10.choose_config = lambda size, C, device="cuda": {"bs": 4, "accum": 2, "grad_ckpt": False}   # CUDA-only probe
kw = dict(epochs=4, eval_every=2, device="cpu", score_bs=8)


def session_chain(budget_h):
    with tempfile.TemporaryDirectory() as root:
        prev, n = None, 0
        while True:
            out = os.path.join(root, f"s{n}", "out"); os.makedirs(out)
            P10.INPUT_ROOT = os.path.join(root, f"s{n-1}") if prev else os.path.join(root, "none")
            st = P10.run("base", 0, C, out, budget_h=budget_h, **kw)
            prev, n = out, n + 1
            if st == "done": break
            assert n < 50
        tag = "iap20_base_s0"
        r = {k: json.load(open(os.path.join(out, f"{tag}_{k}.json"))) for k in ("done", "test", "val", "train_log")}
        assert not os.path.exists(os.path.join(out, f"{tag}_ckpt.pt"))
        return r, n


ref, n_ref = session_chain(1e3)
chain, n_ch = session_chain(2e-7)        # pauses after every optimiser step
print("sessions:", n_ref, "vs", n_ch)
print("best:", ref["done"], chain["done"])
print("val_hist:", ref["train_log"]["val_hist"], chain["train_log"]["val_hist"])
dt = max(abs(a - b) for q in ref["test"] for a, b in zip(ref["test"][q], chain["test"][q]))
print(f"max test-probability difference {dt:.2e}")
assert n_ref == 1 and n_ch > 5 and ref["done"] == chain["done"] and dt < 1e-6
assert ref["train_log"]["val_hist"] == chain["train_log"]["val_hist"]
print("ALL PASS")
