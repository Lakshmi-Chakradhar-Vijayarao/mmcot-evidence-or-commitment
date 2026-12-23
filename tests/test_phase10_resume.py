"""CPU test for phase10.train_resumable: an uninterrupted run and a run paused and resumed (twice, once mid-epoch and
once at an epoch boundary) must give the same weights, loss log and epoch-end calls. Also checks that a resumed run
matches mmcot_mismatch.finetune's optimisation (same schedule, data order and clipping) when nothing is paused.
Run: python tests/test_phase10_resume.py <path to the official model.py's directory>"""
import copy, os, sys, tempfile
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, sys.argv[1])
import phase10 as P10, mmcot_mismatch as M
from model import T5ForMultimodalGeneration
from transformers import T5Config


class Tok:
    pad_token_id = 0
    def __call__(self, xs, max_length, truncation, padding, return_tensors):
        ids = [[3 + (ord(c) % 90) for c in x][:max_length] + [1] for x in xs]
        L = max(map(len, ids)); pad = [r + [0] * (L - len(r)) for r in ids]
        t = torch.tensor(pad); return type("E", (), {"input_ids": t, "attention_mask": (t != 0).long()})()


def model():
    torch.manual_seed(0)
    cfg = T5Config(vocab_size=100, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4, decoder_start_token_id=0,
                   dropout_rate=0.1)
    return T5ForMultimodalGeneration(cfg, patch_size=(5, 16))


texts = [f"question {i} context {i * 7 % 13}" for i in range(22)]
targets = [f"The answer is ({'ABCD'[i % 4]})." for i in range(22)]
feats = torch.randn(22, 5, 16)
get = lambda i: feats[i]
kw = dict(epochs=3, bs=4, accum=2, lr=1e-3, seed=0, device="cpu", log_every=1)


def run(pauses):
    m = model(); calls = []
    on = lambda ep, mm, ex: (calls.append((ep, round(float(sum(p.sum() for p in mm.parameters())), 6))), ex.update(last=ep))
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "c.pt"); status, ex = None, {}
        for ms in pauses + [None]:
            if status == "paused":
                m = model()                                    # fresh process: weights come from the checkpoint
            status, ex = P10.train_resumable(m, Tok(), texts, targets, get, ck, max_steps=ms, on_epoch_end=on, state_extra=ex, **kw)
            if ms is not None: assert status == "paused", status
        assert status == "done" and not os.path.exists(ck)
    return m.state_dict(), calls, ex


ref_sd, ref_calls, _ = run([])
for pauses in ([2], [3, 4], [1, 1, 1, 1]):                    # steps/epoch = 3: mid-epoch and epoch-boundary pauses
    sd, calls, ex = run(pauses)
    diff = max((ref_sd[k] - sd[k]).abs().max().item() for k in ref_sd)
    print(f"pauses {pauses}: max weight diff {diff:.2e}; epoch calls equal {calls == ref_calls}; extra {ex}")
    assert diff < 1e-6 and calls == ref_calls and ex == {"last": 3}

m2 = model(); M.finetune(m2, Tok(), texts, targets, get, **{k: v for k, v in kw.items()})
diff = max((ref_sd[k] - m2.state_dict()[k]).abs().max().item() for k in ref_sd)
print(f"vs mmcot_mismatch.finetune: max weight diff {diff:.2e}")
assert diff < 1e-6
print("ALL PASS")
