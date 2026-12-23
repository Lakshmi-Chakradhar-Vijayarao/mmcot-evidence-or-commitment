"""CPU test for phase13 (PLAN_v13 Part B) with a tiny multimodal T5 on a ScienceQA subset (transformers 4.30 env).
Checks: halves partition the training split and are subject-stratified; s1 trains, saves, generates for exactly the
held-out half, resumes generation from a partial file without retraining; s2 refuses missing rationales, completes end
to end, and writes test, test_IMG_blank and every PLAN_v12 condition file; IMG_blank scores differ from real ones.
Run: python tests/test_phase13.py <mm-cot repo> <problems.json> <pid_splits.json> <base rationales json>"""
import json, os, sys, tempfile
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, PJ, SJ, GJ = sys.argv[1:5]
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
import mmcot_mismatch as M, phase12 as P12, phase13 as P13
from model import T5ForMultimodalGeneration
from transformers import T5Config


class Tok:
    pad_token_id = 0
    @classmethod
    def from_pretrained(cls, _): return cls()
    def __call__(self, xs, max_length=None, truncation=False, padding=False, return_tensors=None):
        ids = [[3 + (ord(c) % 90) for c in x][:min(max_length or 48, 48)] + [1] for x in xs]
        if return_tensors is None: return {"input_ids": ids}
        L = max(map(len, ids)); t = torch.tensor([r + [0] * (L - len(r)) for r in ids])
        return type("E", (), {"input_ids": t, "attention_mask": (t != 0).long()})()
    def batch_decode(self, g, skip_special_tokens=True, clean_up_tokenization_spaces=True):
        return ["Solution: " + "".join(chr(97 + int(i) % 26) for i in r if int(i) > 2)[:20] for r in g]


class T5:
    @staticmethod
    def from_pretrained(_, patch_size):
        cfg = T5Config(vocab_size=100, d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=4, decoder_start_token_id=0,
                       eos_token_id=1, pad_token_id=0)
        return T5ForMultimodalGeneration(cfg, patch_size=patch_size)


P = json.load(open(PJ)); S = json.load(open(SJ))
M.add_captions(P, json.load(open(os.path.join(REPO, "data", "instruct_captions.json")))["captions"])
te = S["test"]; gen = dict(zip(te, json.load(open(GJ))["preds"]))

H0, H1 = P13.split_train(P, S["train"])
assert not set(H0) & set(H1) and set(H0) | set(H1) == set(S["train"]), "halves must partition train"
for subj in {P[q]["subject"] for q in S["train"]}:
    a, b = sum(P[q]["subject"] == subj for q in H0), sum(P[q]["subject"] == subj for q in H1)
    assert abs(a - b) <= 1, (subj, a, b)
print("split ok:", len(H0), len(H1))

tr = H0[:6] + H1[:6]; va = S["val"][:8]
nm = {q: str(i) for i, q in enumerate(tr + va + te)}
feats = torch.randn(len(nm), 145, 1024)
C = dict(P=P, tr=tr, va=va, te=te[:10], feats=feats, name_map=nm, gen_val={q: gen[te[0]] for q in va}, gen_test=gen, T5=T5, Tok=Tok)
orig_all = P12.all_conditions
P12.all_conditions = lambda P_, t, g, seed=0: (lambda r: ({k: dict(list(v.items())[:4]) for k, v in r[0].items()}, *r[1:]))(orig_all(P_, t, g, seed))
orig_split = P13.split_train
P13.split_train = lambda P_, tr_, seed=0: (tr[:6], tr[6:])
with tempfile.TemporaryDirectory() as out:
    oof = {}
    for k in (0, 1):
        g = P13.s1(k, C, out, epochs=1, device="cpu", gen_bs=4, chunk=4)
        assert set(g) == set(P13.split_train(P, tr)[k]), "s1 must generate for exactly its held-out half"
        oof.update(g)
    f0 = os.path.join(out, "p13s1_f0_rationales.json"); part = json.load(open(f0)); kept = dict(list(part.items())[:2])
    json.dump(kept, open(f0, "w")); mt = os.path.getmtime(os.path.join(out, "p13s1_f0_weights_fp16.pt"))
    g = P13.s1(0, C, out, epochs=1, device="cpu", gen_bs=4, chunk=4)
    assert set(g) == set(tr[:6]) and os.path.getmtime(os.path.join(out, "p13s1_f0_weights_fp16.pt")) == mt, "resume must not retrain"
    assert all(g[q] == kept[q] for q in kept), "resume must keep existing rationales"
    print("s1 ok (generate, resume)")
    try:
        P13.s2(0, C, out, {q: oof[q] for q in tr[1:]}, epochs=2, device="cpu", score_bs=8); raise AssertionError("missing not caught")
    except ValueError as e:
        print("missing rationale caught:", e)
    P13.s2(0, C, out, oof, epochs=2, device="cpu", score_bs=8)
    files = set(os.listdir(out))
    need = {f"p13mm_crossfit_s0_{n}" for n in ("weights_fp16.pt", "test.json", "test_IMG_blank.json", "train_log.json")} | \
           {f"p13mm_crossfit_s0_ri_{c}.json" for c in P12.NEW_CONDS + ["ORIG", "E+T_TEXT_OTHER", "PERM"]}
    assert need <= files, need - files
    r = json.load(open(os.path.join(out, "p13mm_crossfit_s0_test.json"))); b = json.load(open(os.path.join(out, "p13mm_crossfit_s0_test_IMG_blank.json")))
    assert set(r) == set(b) == set(te[:10])
    assert any(abs(x - y) > 1e-6 for q in r for x, y in zip(r[q], b[q])), "blank images must change scores"
    print("s2 ok:", len(files), "files")
P13.split_train = orig_split
print("ALL PASS")
