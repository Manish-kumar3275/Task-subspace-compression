import gc, json, math, os, re, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = False
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEV}, GPU: {torch.cuda.get_device_name(0) if DEV=='cuda' else 'CPU'}", flush=True)

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

gsm = load_dataset("openai/gsm8k", "main")
wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
stories_iter = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
stories_texts = [x["text"] for _, x in zip(range(2000), stories_iter)]

def clean_sol(a):
    reasoning, final = a.split("####")
    reasoning = re.sub(r"<<.*?>>", "", reasoning).strip()
    return f"{reasoning}\nSo the answer is {final.strip()}."

# ==============================================================================
# PART 1: Qwen2.5-0.5B Adversarial-Optimization Control for LEARNTASK
# ==============================================================================
print("\n========== PART 1: 0.5B ADVERSARIAL OPTIMIZATION CONTROL ==========", flush=True)
MODEL_05 = "Qwen/Qwen2.5-0.5B"
tok = AutoTokenizer.from_pretrained(MODEL_05)
model = AutoModelForCausalLM.from_pretrained(MODEL_05, torch_dtype=torch.float32).to(DEV)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

D = model.config.hidden_size
L = model.config.num_hidden_layers
Fr = L + 1
LATE_FRAMES = list(range(16, 25))
CHUNK = 512
CAL_CHUNKS = 384
N_PPL_CHUNKS = 100
PROTECT_Q = 16
LEARN_STEPS = 150
LEARN_LR_SCALE = 0.06
LEARN_BETA = 1.0
LEARN_LAMBDA = 20.0
LEARN_SLACK = 0.05
NLL_CAP = 6.0
LBS = 2
PPL_BS = 4

def to_chunks(ids, n, offset=0):
    s = offset * CHUNK
    return torch.tensor(ids[s:s + n * CHUNK], dtype=torch.long).view(n, CHUNK)

# Build calibration GSM8K with numeric, non-numeric-answer, and random-10% masks
math_parts, math_spans = [], []
pos = 0
for ex in gsm["train"].select(range(4, len(gsm["train"]))):
    q = f"Question: {ex['question']}\nAnswer:"
    a = f" {clean_sol(ex['answer'])}\n\n"
    math_parts.append(q); math_spans.append((pos, pos + len(q), 0)); pos += len(q)
    math_parts.append(a); math_spans.append((pos, pos + len(a), 1)); pos += len(a)
    if pos > CAL_CHUNKS * CHUNK * 6:
        break
math_text = "".join(math_parts)
enc_m = tok(math_text, add_special_tokens=False, return_offsets_mapping=True)
ids_m_all, offs_m = enc_m["input_ids"], enc_m["offset_mapping"]
is_num = np.zeros(len(ids_m_all), dtype=np.bool_)
is_nonnum_ans = np.zeros(len(ids_m_all), dtype=np.bool_)
si = 0
for ti, (st, en) in enumerate(offs_m):
    while si < len(math_spans) and math_spans[si][1] <= st:
        si += 1
    if si < len(math_spans) and math_spans[si][2] == 1:
        sub = math_text[st:en]
        if any(ch.isdigit() for ch in sub):
            is_num[ti] = True
        elif any(ch.isalpha() for ch in sub):
            is_nonnum_ans[ti] = True

ids_math = to_chunks(ids_m_all, CAL_CHUNKS, 0)
tgt_num_cal = torch.tensor(is_num[:CAL_CHUNKS * CHUNK], dtype=torch.bool).view(CAL_CHUNKS, CHUNK)
tgt_nonnum_cal = torch.tensor(is_nonnum_ans[:CAL_CHUNKS * CHUNK], dtype=torch.bool).view(CAL_CHUNKS, CHUNK)
rng_mask = np.random.default_rng(42)
tgt_rand10_cal = torch.tensor(rng_mask.random((CAL_CHUNKS, CHUNK)) < 0.10, dtype=torch.bool)

n_gen = CAL_CHUNKS // 2
ids_wiki = to_chunks(tok.encode("".join(wiki["train"]["text"][:20000]), add_special_tokens=False), n_gen, 0)
ids_story = to_chunks(tok.encode("\n\n".join(stories_texts), add_special_tokens=False), n_gen, 0)
gen_pool = torch.stack([ids_wiki, ids_story], 1).reshape(-1, CHUNK)

# Test chunks + masks
test_parts, test_spans = [], []
pos = 0
for ex in gsm["test"]:
    q = f"Question: {ex['question']}\nAnswer:"
    a = f" {clean_sol(ex['answer'])}\n\n"
    test_parts.append(q); test_spans.append((pos, pos + len(q), 0)); pos += len(q)
    test_parts.append(a); test_spans.append((pos, pos + len(a), 1)); pos += len(a)
    if pos > N_PPL_CHUNKS * CHUNK * 6:
        break
test_text = "".join(test_parts)
enc_t = tok(test_text, add_special_tokens=False, return_offsets_mapping=True)
ids_t_all, offs_t = enc_t["input_ids"], enc_t["offset_mapping"]
t_num = np.zeros(len(ids_t_all), dtype=np.bool_)
t_nonnum = np.zeros(len(ids_t_all), dtype=np.bool_)
si = 0
for ti, (st, en) in enumerate(offs_t):
    while si < len(test_spans) and test_spans[si][1] <= st:
        si += 1
    if si < len(test_spans) and test_spans[si][2] == 1:
        sub = test_text[st:en]
        if any(ch.isdigit() for ch in sub):
            t_num[ti] = True
        elif any(ch.isalpha() for ch in sub):
            t_nonnum[ti] = True

ppl_gsm_ids = to_chunks(ids_t_all, N_PPL_CHUNKS, 0)
ppl_num_mask = torch.tensor(t_num[:N_PPL_CHUNKS * CHUNK], dtype=torch.bool).view(N_PPL_CHUNKS, CHUNK)
ppl_nonnum_mask = torch.tensor(t_nonnum[:N_PPL_CHUNKS * CHUNK], dtype=torch.bool).view(N_PPL_CHUNKS, CHUNK)
rng_tmask = np.random.default_rng(123)
ppl_rand10_mask = torch.tensor(rng_tmask.random((N_PPL_CHUNKS, CHUNK)) < 0.10, dtype=torch.bool)
wiki_test_ids = to_chunks(tok.encode("\n\n".join(wiki["test"]["text"]), add_special_tokens=False), N_PPL_CHUNKS, 0)

def _out(o): return o[0] if isinstance(o, tuple) else o
def _rep(o, h): return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

@torch.no_grad()
def collect_cov(ids, bs=8):
    covs = [torch.zeros(D, D, dtype=torch.float64, device=DEV) for _ in range(Fr)]
    sums = [torch.zeros(D, dtype=torch.float64, device=DEV) for _ in range(Fr)]
    ntok = [0]
    def make(f):
        def hook(mod, args, out):
            x = _out(out).float()
            xn = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, D)
            covs[f] += (xn.T @ xn).double()
            sums[f] += x.reshape(-1, D).sum(0).double()
            if f == 0: ntok[0] += xn.shape[0]
        return hook
    handles = [model.model.embed_tokens.register_forward_hook(make(0))]
    handles += [blk.register_forward_hook(make(i + 1)) for i, blk in enumerate(model.model.layers)]
    try:
        for i in range(0, len(ids), bs):
            model.model(input_ids=ids[i:i + bs].to(DEV), use_cache=False)
    finally:
        for h in handles: h.remove()
    return torch.stack([c.cpu() for c in covs]) / ntok[0], torch.stack([s.cpu() for s in sums]) / ntok[0]

t0 = time.time()
S_T, mu_T = collect_cov(ids_math)
S_W, mu_W = collect_cov(ids_wiki)
S_S, mu_S = collect_cov(ids_story)
S_G = (S_W + S_S) / 2.0
MU = ((mu_T + (mu_W + mu_S) / 2.0) / 2.0).float()
print(f"0.5B covariances in {time.time()-t0:.1f}s", flush=True)

U_PROT = torch.empty(Fr, D, PROTECT_Q, dtype=torch.float64)
DELTA_P = torch.empty(Fr, D, D, dtype=torch.float32)
I_D = torch.eye(D, dtype=torch.float64)
for f in range(Fr):
    Sh = (S_T[f] + S_G[f]) / 2.0
    w, V = torch.linalg.eigh((Sh + Sh.T) / 2.0)
    U_PROT[f] = V[:, torch.argsort(w, descending=True)[:PROTECT_Q]]
    Pm = I_D - U_PROT[f] @ U_PROT[f].T
    wd, Vd = torch.linalg.eigh(Pm @ (((S_T[f] - S_G[f]) + (S_T[f] - S_G[f]).T) / 2.0) @ Pm)
    DELTA_P[f] = Vd[:, torch.argsort(wd, descending=True)].float()

def lm_loss(ids, mask=None):
    x = ids.to(DEV)
    hid = model.model(input_ids=x, use_cache=False).last_hidden_state[:, :-1]
    tgt = x[:, 1:]
    if mask is not None:
        m_ = mask[:, 1:].to(DEV)
        hid, tgt = hid[m_], tgt[m_]
    else:
        hid, tgt = hid.reshape(-1, D), tgt.reshape(-1)
    if tgt.numel() == 0:
        return hid.sum() * 0.0
    return F.cross_entropy(model.lm_head(hid).float(), tgt)

@torch.no_grad()
def eval_all_losses(Pdict):
    handles = []
    for f, P in Pdict.items():
        mu = MU[f].to(DEV); Pf = P.to(DEV)
        def mk(mu_=mu, P_=Pf):
            def hook(mod, args, out):
                h = _out(out)
                return _rep(out, h - ((h - mu_) @ P_) @ P_.T)
            return hook
        mod = model.model.embed_tokens if f == 0 else model.model.layers[f - 1]
        handles.append(mod.register_forward_hook(mk()))
    try:
        sums = {"num": 0.0, "nonnum": 0.0, "rand10": 0.0, "wiki": 0.0}
        cnts = {"num": 0, "nonnum": 0, "rand10": 0, "wiki": 0}
        for i in range(0, len(ppl_gsm_ids), PPL_BS):
            x = ppl_gsm_ids[i:i+PPL_BS].to(DEV)
            hid = model.model(input_ids=x, use_cache=False).last_hidden_state[:, :-1]
            tgt = x[:, 1:]
            logits = model.lm_head(hid).float()
            tok_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
            for key, m_all in [("num", ppl_num_mask), ("nonnum", ppl_nonnum_mask), ("rand10", ppl_rand10_mask)]:
                m = m_all[i:i+PPL_BS][:, 1:].to(DEV)
                sums[key] += float(tok_loss[m].sum())
                cnts[key] += int(m.sum())
        for i in range(0, len(wiki_test_ids), PPL_BS):
            x = wiki_test_ids[i:i+PPL_BS].to(DEV)
            hid = model.model(input_ids=x, use_cache=False).last_hidden_state[:, :-1].reshape(-1, D)
            tgt = x[:, 1:].reshape(-1)
            sums["wiki"] += float(F.cross_entropy(model.lm_head(hid).float(), tgt, reduction="sum"))
            cnts["wiki"] += int(tgt.numel())
    finally:
        for h in handles: h.remove()
    return {k: sums[k] / cnts[k] for k in sums}

dense_l = eval_all_losses({})
print("0.5B Dense losses:", {k: round(v, 4) for k, v in dense_l.items()}, flush=True)

def train_ctrl(target_name, tgt_mask_cal, init_mode, seed=0):
    frames = LATE_FRAMES
    r_dim = 8
    ref_bases = [DELTA_P[f][:, :r_dim].clone() for f in frames]
    budget = [float((B.double() * (S_T[f] @ B.double())).sum()) for B, f in zip(ref_bases, frames)]
    if init_mode == "taskspec":
        init = [DELTA_P[f][:, :r_dim].clone() for f in frames]
    else:
        g = torch.Generator().manual_seed(200 + seed)
        init = []
        for f in frames:
            B = torch.randn(D, r_dim, generator=g)
            Up = U_PROT[f].float()
            B = B - Up @ (Up.T @ B)
            Q, _ = torch.linalg.qr(B)
            init.append(Q)
    W = [torch.nn.Parameter(B.to(DEV)) for B in init]
    Sb = [S_T[f].float().to(DEV) for f in frames]
    Up = [U_PROT[f].float().to(DEV) for f in frames]
    opt = torch.optim.Adam(W, lr=LEARN_LR_SCALE / math.sqrt(D))
    Pcur = {}
    handles = []
    for f in frames:
        mu = MU[f].to(DEV)
        def mk(f_=f, mu_=mu):
            def hook(mod, args, out):
                h = _out(out); P = Pcur[f_]
                return _rep(out, h - ((h - mu_) @ P) @ P.T)
            return hook
        mod = model.model.embed_tokens if f == 0 else model.model.layers[f - 1]
        handles.append(mod.register_forward_hook(mk()))
    rng = np.random.default_rng(3000 + seed)
    try:
        for step in range(LEARN_STEPS):
            pen = 0.0
            for j, f in enumerate(frames):
                Wj = W[j] - Up[j] @ (Up[j].T @ W[j])
                Q, _ = torch.linalg.qr(Wj)
                Pcur[f] = Q
                rv = (Q * (Sb[j] @ Q)).sum()
                pen = pen + torch.relu(rv - budget[j] * (1 + LEARN_SLACK)) / budget[j]
            ti = torch.as_tensor(rng.integers(0, len(ids_math), LBS))
            gi = torch.as_tensor(rng.integers(0, len(gen_pool), LBS))
            opt.zero_grad()
            with torch.enable_grad():
                l1 = lm_loss(ids_math[ti], tgt_mask_cal[ti])
                (-l1.clamp(max=NLL_CAP)).backward(retain_graph=True)
                l2 = lm_loss(gen_pool[gi], None)
                (LEARN_BETA * l2 + LEARN_LAMBDA * pen).backward()
            opt.step()
    finally:
        for h in handles: h.remove()
    Pout = {}
    for j, f in enumerate(frames):
        with torch.no_grad():
            Wj = W[j].detach() - Up[j] @ (Up[j].T @ W[j].detach())
            Q, _ = torch.linalg.qr(Wj)
            Pout[f] = Q.cpu()
    ev = eval_all_losses(Pout)
    rv_t = float(np.mean([float((Pout[f].double() * (S_T[f] @ Pout[f].double())).sum()) / D for f in frames]))
    ov_ts8 = float(np.mean([float((Pout[f].T @ DELTA_P[f][:, :8]).pow(2).sum() / r_dim) for f in frames]))
    out = {
        "target": target_name, "init": init_mode, "rv_task": round(rv_t, 5), "ov_ts8": round(ov_ts8, 4),
        "d_num": round(ev["num"] - dense_l["num"], 4),
        "d_nonnum": round(ev["nonnum"] - dense_l["nonnum"], 4),
        "d_rand10": round(ev["rand10"] - dense_l["rand10"], 4),
        "d_wiki": round(ev["wiki"] - dense_l["wiki"], 4),
    }
    print(f"CTRL {target_name} ({init_mode}): {out}", flush=True)
    return out

part1_results = {"dense": {k: round(v, 4) for k, v in dense_l.items()}, "controls": []}
for tname, tmask in [("NONNUM_ANS", tgt_nonnum_cal), ("RAND10_GSM", tgt_rand10_cal)]:
    for imode in ["taskspec", "random"]:
        part1_results["controls"].append(train_ctrl(tname, tmask, imode, seed=0))

del model, S_T, S_W, S_S, S_G, MU, U_PROT, DELTA_P
gc.collect(); torch.cuda.empty_cache()
print(json.dumps(part1_results, indent=2))
