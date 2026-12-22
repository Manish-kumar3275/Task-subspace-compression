import gc, json, math, os, re, time, random
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = False
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEV}, GPU: {torch.cuda.get_device_name(0) if DEV=='cuda' else 'CPU'}", flush=True)

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
SEED = 0
CHUNK = 512
PROTECT_Q = 16
LEARN_STEPS = 150
LEARN_LR_SCALE = 0.06
LEARN_BETA = 1.0
LEARN_LAMBDA = 20.0
LEARN_SLACK = 0.05
NLL_CAP = 6.0
CAL_CHUNKS = 384
N_PPL_CHUNKS = 100
CAL_BS = 8
PPL_BS = 4
LBS = 2

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32).to(DEV)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

D = model.config.hidden_size
L = model.config.num_hidden_layers
Fr = L + 1
WINDOWS = {"early": list(range(0, 8)), "mid": list(range(8, 16)), "late": list(range(16, 25))}
print(f"Loaded {MODEL_NAME}: D={D}, L={L}, Fr={Fr}", flush=True)

# --- Build exact calibration & test chunks ---
gsm = load_dataset("openai/gsm8k", "main")
wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
stories_iter = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
stories_texts = [x["text"] for _, x in zip(range(2000), stories_iter)]

def clean_sol(a):
    a = re.sub(r"<<[^>]*>>", "", a)
    m = re.search(r"####\s*(.+)", a)
    ans = m.group(1).strip() if m else ""
    body = re.sub(r"####.*", "", a).strip()
    return f"{body}\nSo the answer is {ans}"

def encode_text(txt):
    return tok.encode(txt, add_special_tokens=False)

def to_chunks(ids, n, offset=0):
    s = offset * CHUNK
    arr = ids[s:s + n * CHUNK]
    return torch.tensor(arr, dtype=torch.long).view(n, CHUNK)

# Calibration GSM8K (skip examples 0-3 reserved for 4-shot prompt)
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
ids_m_all = enc_m["input_ids"]
offs_m = enc_m["offset_mapping"]

# Build numeric answer token mask on calibration math text
is_ans = np.zeros(len(ids_m_all), dtype=np.bool_)
is_num = np.zeros(len(ids_m_all), dtype=np.bool_)
si = 0
for ti, (st, en) in enumerate(offs_m):
    while si < len(math_spans) and math_spans[si][1] <= st:
        si += 1
    if si < len(math_spans) and math_spans[si][2] == 1:
        is_ans[ti] = True
        sub = math_text[st:en]
        if any(ch.isdigit() for ch in sub):
            is_num[ti] = True

ids_math = to_chunks(ids_m_all, CAL_CHUNKS, 0)
tgt_task = torch.tensor(is_num[:CAL_CHUNKS * CHUNK], dtype=torch.bool).view(CAL_CHUNKS, CHUNK)

n_gen = CAL_CHUNKS // 2
ids_wiki = to_chunks(encode_text("".join(wiki["train"]["text"][:20000])), n_gen, 0)
ids_story = to_chunks(encode_text("\n\n".join(stories_texts)), n_gen, 0)
gen_pool = torch.stack([ids_wiki, ids_story], 1).reshape(-1, CHUNK)

# Test chunks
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
ids_t_all = enc_t["input_ids"]
offs_t = enc_t["offset_mapping"]
t_num = np.zeros(len(ids_t_all), dtype=np.bool_)
si = 0
for ti, (st, en) in enumerate(offs_t):
    while si < len(test_spans) and test_spans[si][1] <= st:
        si += 1
    if si < len(test_spans) and test_spans[si][2] == 1:
        if any(ch.isdigit() for ch in test_text[st:en]):
            t_num[ti] = True

ppl_gsm_ids = to_chunks(ids_t_all, N_PPL_CHUNKS, 0)
ppl_gsm_num = torch.tensor(t_num[:N_PPL_CHUNKS * CHUNK], dtype=torch.bool).view(N_PPL_CHUNKS, CHUNK)
wiki_test_ids = to_chunks(encode_text("\n\n".join(wiki["test"]["text"])), N_PPL_CHUNKS, 0)

def _out(o): return o[0] if isinstance(o, tuple) else o
def _rep(o, h): return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

@torch.no_grad()
def collect_cov(ids, bs=CAL_BS):
    covs = [torch.zeros(D, D, dtype=torch.float64, device=DEV) for _ in range(Fr)]
    sums = [torch.zeros(D, dtype=torch.float64, device=DEV) for _ in range(Fr)]
    ntok = [0]
    def make(f):
        def hook(mod, args, out):
            x = _out(out).float()
            xn = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)).reshape(-1, D)
            covs[f] += (xn.T @ xn).double()
            sums[f] += x.reshape(-1, D).sum(0).double()
            if f == 0:
                ntok[0] += xn.shape[0]
        return hook
    handles = [model.model.embed_tokens.register_forward_hook(make(0))]
    handles += [blk.register_forward_hook(make(i + 1)) for i, blk in enumerate(model.model.layers)]
    try:
        for i in range(0, len(ids), bs):
            model.model(input_ids=ids[i:i + bs].to(DEV), use_cache=False)
    finally:
        for h in handles: h.remove()
    S = torch.stack([c.cpu() for c in covs]) / ntok[0]
    mu = torch.stack([s.cpu() for s in sums]) / ntok[0]
    del covs, sums; torch.cuda.empty_cache()
    return S, mu

t0 = time.time()
S_T, mu_T = collect_cov(ids_math)
S_W, mu_W = collect_cov(ids_wiki)
S_S, mu_S = collect_cov(ids_story)
S_G = (S_W + S_S) / 2.0
MU = ((mu_T + (mu_W + mu_S) / 2.0) / 2.0).float()
print(f"Covariances collected in {time.time()-t0:.1f}s", flush=True)

# Top-16 protected shared directions + macro bases + DELTA_P
U_PROT = torch.empty(Fr, D, PROTECT_Q, dtype=torch.float64)
TASK_FULL = torch.empty(Fr, D, D, dtype=torch.float32)
GEN_FULL = torch.empty(Fr, D, D, dtype=torch.float32)
DELTA_P = torch.empty(Fr, D, D, dtype=torch.float32)
I_D = torch.eye(D, dtype=torch.float64)

for f in range(Fr):
    Sh = (S_T[f] + S_G[f]) / 2.0
    w, V = torch.linalg.eigh((Sh + Sh.T) / 2.0)
    U_PROT[f] = V[:, torch.argsort(w, descending=True)[:PROTECT_Q]]
    wt, Vt = torch.linalg.eigh((S_T[f] + S_T[f].T) / 2.0)
    TASK_FULL[f] = Vt[:, torch.argsort(wt, descending=True)].float()
    wg, Vg = torch.linalg.eigh((S_G[f] + S_G[f].T) / 2.0)
    GEN_FULL[f] = Vg[:, torch.argsort(wg, descending=True)].float()
    Pm = I_D - U_PROT[f] @ U_PROT[f].T
    wd, Vd = torch.linalg.eigh(Pm @ (((S_T[f] - S_G[f]) + (S_T[f] - S_G[f]).T) / 2.0) @ Pm)
    DELTA_P[f] = Vd[:, torch.argsort(wd, descending=True)].float()

# Digit unembedding subspace (rank 10 for '0'..'9')
digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
W_digits = model.lm_head.weight[digit_ids].detach().float().cpu().T  # (D, 10)
U_DIGITS, _ = torch.linalg.qr(W_digits)  # (D, 10)

def overlap(A, B):
    # A: (D, r), B: (D, k) -> fraction of A's subspace inside span(B)
    r = A.shape[1]
    return float((A.float().T @ B.float()).pow(2).sum() / r)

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
def eval_losses(Pdict):
    handles = []
    for f, P in Pdict.items():
        mu = MU[f].to(DEV)
        Pf = P.to(DEV)
        def mk(mu_=mu, P_=Pf):
            def hook(mod, args, out):
                h = _out(out)
                return _rep(out, h - ((h - mu_) @ P_) @ P_.T)
            return hook
        mod = model.model.embed_tokens if f == 0 else model.model.layers[f - 1]
        handles.append(mod.register_forward_hook(mk()))
    try:
        num_sum, num_cnt = 0.0, 0
        for i in range(0, len(ppl_gsm_ids), PPL_BS):
            x = ppl_gsm_ids[i:i+PPL_BS].to(DEV)
            m = ppl_gsm_num[i:i+PPL_BS][:, 1:].to(DEV)
            hid = model.model(input_ids=x, use_cache=False).last_hidden_state[:, :-1]
            tgt = x[:, 1:]
            h_m, t_m = hid[m], tgt[m]
            if t_m.numel() > 0:
                num_sum += float(F.cross_entropy(model.lm_head(h_m).float(), t_m, reduction="sum"))
                num_cnt += int(t_m.numel())
        wiki_sum, wiki_cnt = 0.0, 0
        for i in range(0, len(wiki_test_ids), PPL_BS):
            x = wiki_test_ids[i:i+PPL_BS].to(DEV)
            hid = model.model(input_ids=x, use_cache=False).last_hidden_state[:, :-1].reshape(-1, D)
            tgt = x[:, 1:].reshape(-1)
            wiki_sum += float(F.cross_entropy(model.lm_head(hid).float(), tgt, reduction="sum"))
            wiki_cnt += int(tgt.numel())
    finally:
        for h in handles: h.remove()
    return num_sum / num_cnt, wiki_sum / wiki_cnt

dense_num, dense_wiki = eval_losses({})
print(f"Dense held-out: num={dense_num:.4f}, wiki={dense_wiki:.4f}", flush=True)

def train_learntask(window, r_dim, init_mode="taskspec", seed=0, budget_r=None):
    frames = WINDOWS[window]
    if budget_r is None:
        budget_r = r_dim
    # Budget matches TASKSPEC of rank budget_r (or r_dim)
    ref_bases = [DELTA_P[f][:, :budget_r].clone() for f in frames]
    budget = [float((B.double() * (S_T[f] @ B.double())).sum()) for B, f in zip(ref_bases, frames)]
    if init_mode == "taskspec":
        init = [DELTA_P[f][:, :r_dim].clone() for f in frames]
    elif init_mode == "random":
        g = torch.Generator().manual_seed(100 + seed)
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
    rng = np.random.default_rng(1000 * seed + r_dim)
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
                l1 = lm_loss(ids_math[ti], tgt_task[ti])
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
    # Evaluate
    num_l, wiki_l = eval_losses(Pout)
    d_num = num_l - dense_num
    d_wiki = wiki_l - dense_wiki
    rv_t = float(np.mean([float((Pout[f].double() * (S_T[f] @ Pout[f].double())).sum()) / D for f in frames]))
    # Overlaps
    ov_ts8 = float(np.mean([overlap(Pout[f], DELTA_P[f][:, :8]) for f in frames]))
    ov_ts64 = float(np.mean([overlap(Pout[f], DELTA_P[f][:, :64]) for f in frames]))
    ov_t71 = float(np.mean([overlap(Pout[f], TASK_FULL[f][:, :int(0.71*D)]) for f in frames]))
    ov_t43 = float(np.mean([overlap(Pout[f], TASK_FULL[f][:, :int(0.43*D)]) for f in frames]))
    ov_g71 = float(np.mean([overlap(Pout[f], GEN_FULL[f][:, :int(0.71*D)]) for f in frames]))
    ov_dig_mean = float(np.mean([overlap(Pout[f], U_DIGITS) for f in frames]))
    ov_dig_last = overlap(Pout[frames[-1]], U_DIGITS) if (L in Pout) else None
    # Single-frame vs upstream ablation for late window
    split_res = {}
    if window == "late":
        n_last, w_last = eval_losses({L: Pout[L]})
        n_up, w_up = eval_losses({f: Pout[f] for f in frames[:-1]})
        split_res = {
            "last_frame_only_d_num": round(n_last - dense_num, 4),
            "last_frame_only_d_wiki": round(w_last - dense_wiki, 4),
            "frames_16_23_only_d_num": round(n_up - dense_num, 4),
            "frames_16_23_only_d_wiki": round(w_up - dense_wiki, 4),
        }
    return {
        "window": window, "r": r_dim, "init": init_mode, "seed": seed,
        "rv_task": round(rv_t, 5), "d_num": round(d_num, 4), "d_wiki": round(d_wiki, 4),
        "ov_ts8": round(ov_ts8, 4), "ov_ts64": round(ov_ts64, 4),
        "ov_t71": round(ov_t71, 4), "ov_t43": round(ov_t43, 4), "ov_g71": round(ov_g71, 4),
        "ov_digits_mean": round(ov_dig_mean, 4), "ov_digits_last": round(ov_dig_last, 4) if ov_dig_last is not None else None,
        **split_res,
    }

results = {"dense": {"num": round(dense_num, 4), "wiki": round(dense_wiki, 4)}, "runs": []}

# Baseline digit overlap for TASKSPEC late r=8
ts_dig_last = overlap(DELTA_P[L][:, :8], U_DIGITS)
ts_dig_mean = float(np.mean([overlap(DELTA_P[f][:, :8], U_DIGITS) for f in WINDOWS["late"]]))
results["taskspec_late_r8_digits"] = {"mean": round(ts_dig_mean, 4), "last": round(ts_dig_last, 4)}

configs = [
    ("late", 8, "taskspec", 0),
    ("late", 8, "random", 0),
    ("late", 8, "random", 1),
    ("late", 8, "random", 2),
    ("late", 2, "taskspec", 0),
    ("late", 2, "random", 0),
    ("mid", 8, "taskspec", 0),
]

for win, r_dim, mode, sd in configs:
    t1 = time.time()
    res = train_learntask(win, r_dim, mode, sd)
    res["secs"] = round(time.time() - t1, 1)
    results["runs"].append(res)
    print(f"DONE {win} r={r_dim} {mode} s={sd}: d_num={res['d_num']} d_wiki={res['d_wiki']} rv={res['rv_task']} ov_ts8={res['ov_ts8']} ov_t71={res['ov_t71']} dig_last={res['ov_digits_last']} ({res['secs']}s)", flush=True)

# --- Quick Systems Benchmark on T4 (Qwen2.5-0.5B Dense vs M+V 300M vs Slice-71% k=640) ---
@torch.no_grad()
def bench_forward(label, fn_step, n_warmup=5, n_iters=30, batch=8, seq=256):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        fn_step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n_iters):
        fn_step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    toks = n_iters * batch * seq
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return {"label": label, "tok_per_sec": round(toks / dt, 1), "peak_vram_mb": round(vram_mb, 1)}

x_bench = ids_math[:8, :256].to(DEV)
bench_res = []
bench_res.append(bench_forward("0.5B_Dense_494M", lambda: model(input_ids=x_bench, use_cache=False)))
results["systems_bench"] = bench_res

print("=== FINAL_JSON_START ===")
print(json.dumps(results, indent=2))
print("=== FINAL_JSON_END ===")
