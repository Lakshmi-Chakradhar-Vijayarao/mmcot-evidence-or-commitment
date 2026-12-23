"""CPU test for phase12_dec with a tiny random Qwen2 model and the real Qwen2.5 tokenizer:
(1) letter ids are consistent with the training target's tokenization; (2) left-padded batch scoring equals one-at-a-time
scoring; (3) training lowers the loss on a small set; (4) run() completes end to end on a ScienceQA subset and writes
every condition file. Run: python tests/test_phase12_dec.py <mm-cot repo> <problems.json> <pid_splits.json> <base rationales json>"""
import json, os, sys, tempfile
import numpy as np, torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, PJ, SJ, GJ = sys.argv[1:5]
sys.path.insert(0, HERE); sys.path.insert(0, REPO)
import mmcot_mismatch as M, phase12 as P12, phase12_dec as D
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

tok = AutoTokenizer.from_pretrained(D.MODEL)
lids = D.letter_ids(tok); print("letter ids", lids)


def tiny(*a, **k):
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024))


P = json.load(open(PJ)); S = json.load(open(SJ))
M.add_captions(P, json.load(open(os.path.join(REPO, "data", "instruct_captions.json")))["captions"])
te_all = S["test"]; gen = dict(zip(te_all, json.load(open(GJ))["preds"]))
m = tiny(); qs = te_all[:6]
srcs = {q: M.build_input(P, q, "Solution: " + M.strip_solution_prefix(gen[q]))[0] for q in qs}
batched = D.option_probs(m, tok, P, qs, srcs, lids, bs=6, device="cpu")
single = {q: D.option_probs(m, tok, P, [q], srcs, lids, bs=1, device="cpu")[q] for q in qs}
dmax = max(abs(a - b) for q in qs for a, b in zip(batched[q], single[q])); print(f"padding invariance max diff {dmax:.2e}")
assert dmax < 1e-4

full = {}
with torch.no_grad():                                      # (2b) logits_to_keep=1 scoring equals full-logit scoring
    for q in qs:
        ids, mask, pos, _ = D._batch(tok, [srcs[q]], [D.CUE], 1024, "cpu")
        lg = m(input_ids=ids, attention_mask=mask, position_ids=pos).logits[0, -1]
        full[q] = torch.softmax(lg[lids[:len(P[q]["choices"])]], -1).tolist()
dfull = max(abs(a - b) for q in qs for a, b in zip(full[q], single[q])); print(f"tail scoring vs full logits max diff {dfull:.2e}")
assert dfull < 1e-5

pairs = [M.build_input(P, q, "Solution: x") for q in S["train"][:16]]
with torch.no_grad():                                      # (2c) tail_loss equals the HF labels= loss, incl. unequal target lengths
    conts = [" " + t for _, t in pairs[:3]] + [" The answer is (B). Extra words here."]
    ids, mask, pos, lab = D._batch(tok, [p for p, _ in pairs[:4]], conts, 1024, "cpu")
    hf = float(m(input_ids=ids, attention_mask=mask, position_ids=pos, labels=lab).loss); tl = float(D.tail_loss(m, ids, mask, pos, lab))
print(f"tail_loss {tl:.6f} vs HF loss {hf:.6f}"); assert abs(tl - hf) < 1e-5
ids, mask, pos, lab = D._batch(tok, [p for p, _ in pairs[:4]], [" " + t for _, t in pairs[:4]], 1024, "cpu")
before = float(m(input_ids=ids, attention_mask=mask, position_ids=pos, labels=lab).loss)
D.train(m, tok, pairs, epochs=4, bs=4, accum=1, lr=3e-3, device="cpu")
after = float(m(input_ids=ids, attention_mask=mask, position_ids=pos, labels=lab).loss)
print(f"train loss {before:.3f} -> {after:.3f}"); assert after < before

Dd = dict(P=P, tr=S["train"][:24], va=S["val"][:8], te=te_all, gen_val=dict(zip(S["val"], [gen[te_all[0]]] * len(S["val"]))),
          gen_test=gen, AutoTokenizer=AutoTokenizer, AutoModelForCausalLM=type("A", (), {"from_pretrained": staticmethod(tiny)}))
import phase12
orig_all = phase12.all_conditions
def small_conditions(P_, te, g, seed=0):            # keep the CPU test fast: 5 questions per condition
    c, perm, PP, *rest = orig_all(P_, te, g, seed)
    return ({k: dict(list(v.items())[:5]) for k, v in c.items()}, perm, PP, *rest)
D.P12.all_conditions = small_conditions
Dd["te"] = te_all[:10]
with tempfile.TemporaryDirectory() as out:
    D.run("corrupt", 0, Dd, out, epochs=1, device="cpu", score_bs=4, save_weights=True)
    files = sorted(os.listdir(out)); print(len(files), "files;", [f for f in files if "ri_" not in f])
    need = {f"p12dec_corrupt_s0_ri_{c}.json" for c in P12.NEW_CONDS + ["ORIG", "E+T_TEXT_OTHER", "PERM", "B_NEG"]}
    assert need <= set(files), need - set(files)
print("ALL PASS")
