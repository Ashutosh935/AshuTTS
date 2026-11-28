# Builds the paper's section 5b evaluation notebook: duration-perturbation robustness, speed control, long sentences.
# It runs every trained checkpoint attached as a Kaggle dataset (SoftMOT, hard, Gaussian, ablations, seeds, Matcha-TTS)
# through identical conditions on BOTH T4s (one worker process per GPU, models split between them).
# usage: python build_robustness_eval.py <push_dir> <owner> <dataset_slug>
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
push_dir, owner, ds_slug = sys.argv[1:4]
SLUG = "softmot-robustness-eval"

def cell_src(nb_path, prefix):
    nb = json.load(open(nb_path, encoding="utf-8"))
    hits = ["".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith(prefix)]
    assert len(hits) == 1, (nb_path, prefix, len(hits))
    return hits[0]

COMMON = cell_src(os.path.join(ROOT, "softmot-tts-kaggle.ipynb"), "%%writefile /kaggle/working/common.py")
MWRAP = cell_src(os.path.join(HERE, "matcha-baseline-kaggle.ipynb"), "%%writefile /kaggle/working/matcha_wrap.py")

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# SoftMOT-TTS: robustness, speed control and long sentences (paper section 5b)

Every checkpoint in the attached dataset (`*.pt` = a `model_infer.pt` renamed to its run name) goes through **identical** conditions:

| Experiment | What changes | Texts |
|---|---|---|
| A. Duration perturbation | predicted log-durations + σ·ε, ε ~ N(0,1), σ ∈ {0, 0.1, 0.2, 0.3, 0.5}; **the same ε for every model** | 100 OOD sentences (8–20 words) |
| B. Speed control | durations / s, s ∈ {0.7, 0.85, 1.0, 1.25, 1.5} | same 100 |
| C. Long sentences | none | 50 sentences of 30–60 words |

* Texts are **LJSpeech transcripts** (out-of-domain for the IndicTTS-trained models), selected deterministically.
* Metrics: Whisper-small WER/CER, UTMOS, skips (deletions) and repeats (insertions), error rate by position in the sentence (C),
  and speed accuracy |len(s)/len(1)·s − 1| (B).
* ODE noise is seeded per sentence, so the models differ only in their weights.
* **Both GPUs:** one worker per T4, with the models split between them.
""")

code(r"""
import subprocess, sys, os, torch, zipfile, urllib.request
n_gpu = torch.cuda.device_count()
print("CUDA devices:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)])
assert n_gpu >= 2, "This notebook needs Accelerator = GPU T4 x2 (found %d GPU)." % n_gpu
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "vocos", "jiwer", "lightning", "hydra-core==1.3.2", "omegaconf",
                "rich", "conformer==0.3.2", "einops", "gdown", "wget", "diffusers"], check=True)
if not os.path.isdir("/tmp/Matcha-TTS-main"):          # official Matcha-TTS source, needed only for the Matcha checkpoint
    urllib.request.urlretrieve("https://github.com/shivammehta25/Matcha-TTS/archive/refs/heads/main.zip", "/tmp/matcha.zip")
    zipfile.ZipFile("/tmp/matcha.zip").extractall("/tmp")
import glob
CKPTS = sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True))
print("checkpoints:", *CKPTS, sep="\n  ")
assert CKPTS, "attach the checkpoint dataset"
""")

code(r"""
# config.json for common.py = the cfg stored in the first SoftMOT checkpoint (each model overrides it with its own cfg later)
import json
for p in CKPTS:
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if ck.get("model_type") != "matcha-tts":
        json.dump(ck["cfg"], open("/kaggle/working/config.json", "w"), indent=1); SYMBOLS = ck["symbols"]; break
del ck
print("vocab:", "".join(SYMBOLS[3:]))
""")

code(COMMON)
code(MWRAP)

code(r'''
# ---------------- evaluation texts: LJSpeech transcripts (out-of-domain), deterministic selection ----------------
import re, random, json
from datasets import load_dataset
VOCAB = set(SYMBOLS[3:])
def clean(t): return " ".join(str(t).strip().lower().split())
texts = None
for name in ["MikhailT/lj-speech", "keithito/lj_speech"]:
    try:
        ds = load_dataset(name, split="train", streaming=True)
        keys = list(ds.features) if ds.features else list(next(iter(ds)).keys())
        col = next(c for c in ["normalized_text", "text", "transcription"] if c in keys)
        ds = ds.select_columns([col]); texts = [r[col] for r in ds]; print("texts from", name, col, len(texts)); break
    except Exception as e:
        print("failed", name, str(e)[:200])
assert texts, "could not load LJSpeech transcripts (Internet on?)"
ok = []
for t in texts:
    c = clean(t)
    if set(c) <= VOCAB and re.search("[a-z]", c): ok.append(c)
ok = sorted(set(ok)); random.Random(2026).shuffle(ok)
nw = lambda s: len(s.split())
STD = [s for s in ok if 8 <= nw(s) <= 20][:100]
LONG = [s for s in ok if 30 <= nw(s) <= 60][:50]
print(len(STD), "standard sentences, mean", sum(map(nw, STD)) / len(STD), "words")
print(len(LONG), "long sentences, mean", sum(map(nw, LONG)) / len(LONG), "words")
assert len(STD) == 100 and len(LONG) >= 40
json.dump({"std": STD, "long": LONG}, open("/kaggle/working/eval_texts.json", "w"), indent=1)
''')

code(r'''
%%writefile /kaggle/working/robust_worker.py
# One process per GPU. Usage: robust_worker.py <rank> <world>
import os, sys, math, json, re, time
os.environ.setdefault("SOFTMOT_CONFIG", "/kaggle/working/config.json")
sys.path.insert(0, "/kaggle/working")
import numpy as np, torch, librosa, jiwer, glob
rank, world = int(sys.argv[1]), int(sys.argv[2])
torch.cuda.set_device(rank); dev = torch.device("cuda", rank)
import common as C
from vocos import Vocos
from transformers import pipeline
T = json.load(open("/kaggle/working/eval_texts.json")); STD, LONG = T["std"], T["long"]
SIGMAS = [0.0, 0.1, 0.2, 0.3, 0.5]; SPEEDS = [0.7, 0.85, 1.0, 1.25, 1.5]
log = lambda *a: print(f"[gpu{rank} {time.strftime('%H:%M:%S')}]", *a, flush=True)

vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small", device=rank, chunk_length_s=30)
utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(dev).eval()
SR = 24000
def norm_txt(s): return " ".join(re.sub(r"[^a-z' ]", " ", s.lower()).split())
@torch.no_grad()
def mos_of(w): return utmos(torch.from_numpy(w).float()[None].to(dev), SR).item()
def asr_of(w): return norm_txt(asr({"raw": librosa.resample(w, orig_sr=SR, target_sr=16000), "sampling_rate": 16000})["text"])

def eps_for(i, n):                      # identical perturbation noise for every model (depends only on sentence index)
    return torch.from_numpy(np.random.default_rng(10_000 + i).standard_normal(n).astype(np.float32)).to(dev)

# ---------- SoftMOT-family inference with perturbation/speed (same maths as SoftMOTTTS.infer) ----------
@torch.no_grad()
def smt_wav(net, mm, ids, speed=1.0, sigma=0.0, eps=None):
    N = ids.shape[1]; tmask = torch.ones(1, N, dtype=torch.bool, device=dev); tm = tmask[:, None].float()
    e, h = net.enc(ids, tmask)
    logd = net.dp(h, tm).float().clamp(-5, 5)
    if sigma: logd = logd + sigma * eps[None]
    d = torch.exp(logd) / speed
    if C.UPSAMPLER == "hard": d = torch.round(d)
    Tn = max(int(math.ceil(d.sum().item())), 1)
    pi = C.make_plan(d, tmask, Tn, C.TAU_END)
    hup = C.upsample(h.float(), pi); fm = torch.ones(1, 1, Tn, device=dev)
    mu = net.mu_proj(hup); x = torch.randn(1, C.N_MELS, Tn, device=dev) * C.TEMP
    for k in range(C.ODE_STEPS):
        x = x + net.dec(x, torch.full((1,), k / C.ODE_STEPS, device=dev), mu, hup, fm) / C.ODE_STEPS
    return vocos.decode(x * mm[1] + mm[0]).squeeze().float().cpu().numpy()

# ---------- Matcha-TTS: perturb its log-durations by wrapping the official encoder; speed = length_scale ----------
PERT = {"sigma": 0.0, "eps": None}
def wrap_matcha(net):
    orig = net.encoder.forward
    def fwd(*a, **k):
        mu, logw, mask = orig(*a, **k)
        if PERT["sigma"]: logw = logw + PERT["sigma"] * PERT["eps"].view(1, 1, -1)
        return mu, logw, mask
    net.encoder.forward = fwd
@torch.no_grad()
def matcha_wav(net, ids, speed=1.0, sigma=0.0, eps=None):
    PERT.update(sigma=sigma, eps=eps)
    out = net.synthesise(ids, torch.tensor([ids.shape[1]], device=dev), n_timesteps=C.ODE_STEPS, temperature=C.TEMP,
                         length_scale=1.0 / speed)
    return vocos.decode(out["mel"].float()).squeeze().float().cpu().numpy()

def position_errors(refs, hyps, bins=4):
    err, tot, dels, ins = np.zeros(bins), np.zeros(bins), 0, 0
    for r, h in zip(refs, hyps):
        rw = r.split(); n = len(rw)
        if n == 0: continue
        pos = lambda j: min(bins - 1, int(bins * j / n))
        for t in range(n): tot[pos(t)] += 1
        for ch in jiwer.process_words(r, h if h else "<empty>").alignments[0]:
            if ch.type in ("substitute", "delete"):
                for j in range(ch.ref_start_idx, ch.ref_end_idx): err[pos(j)] += 1
                if ch.type == "delete": dels += ch.ref_end_idx - ch.ref_start_idx
            elif ch.type == "insert":
                err[pos(min(ch.ref_start_idx, n - 1))] += ch.hyp_end_idx - ch.hyp_start_idx; ins += ch.hyp_end_idx - ch.hyp_start_idx
    return (err / np.maximum(tot, 1)).tolist(), dels, ins

def score(texts, wavs):
    refs = [norm_txt(t) for t in texts]; hyps = [asr_of(w) for w in wavs]
    hyps = [h if h else "<empty>" for h in hyps]
    mos = [mos_of(w) if len(w) > SR // 4 else 1.0 for w in wavs]          # a collapsed (<0.25 s) output scores 1.0
    pe, dels, ins = position_errors(refs, hyps)
    return dict(wer=jiwer.wer(refs, hyps), cer=jiwer.cer(refs, hyps), utmos=float(np.mean(mos)),
                utmos_ci95=float(1.96 * np.std(mos, ddof=1) / np.sqrt(len(mos))), deletions=dels, insertions=ins,
                pos_err=pe, n_words=sum(len(r.split()) for r in refs),
                seconds=[len(w) / SR for w in wavs])

paths = sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True))[rank::world]
for p in paths:
    name = os.path.splitext(os.path.basename(p))[0]; t0 = time.time()
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sym2id = {s: i for i, s in enumerate(ck["symbols"])}
    ids_of = lambda s: torch.tensor([C.text_to_ids(s, sym2id)], device=dev)
    if ck.get("model_type") == "matcha-tts":
        from matcha_wrap import build_matcha
        C.__dict__.update({k: v for k, v in ck["cfg"].items() if k in ("ODE_STEPS", "TEMP", "N_MELS")})
        net = build_matcha(len(ck["symbols"]), ck["mel_mean"], ck["mel_std"], C.N_MELS).to(dev)
        net.load_state_dict(ck["ema"]); net.eval(); wrap_matcha(net)
        gen = lambda s, i, speed=1.0, sigma=0.0: matcha_wav(net, ids_of(s), speed, sigma, eps_for(i, ids_of(s).shape[1]))
        kind = "matcha"
    else:
        C.__dict__.update(ck["cfg"])                     # UPSAMPLER, TAU_END, dims ... of THIS run
        net = C.SoftMOTTTS(len(ck["symbols"])).to(dev); net.load_state_dict(ck["ema"]); net.eval()
        mm = (ck["mel_mean"], ck["mel_std"])
        gen = lambda s, i, speed=1.0, sigma=0.0: smt_wav(net, mm, ids_of(s), speed, sigma, eps_for(i, ids_of(s).shape[1]))
        kind = C.UPSAMPLER
    def run(texts, **kw):
        out = []
        for i, s in enumerate(texts):
            torch.manual_seed(i); out.append(gen(s, i, **kw))
        return out
    res = {"model": name, "kind": kind, "step": int(ck.get("step", -1)), "perturb": {}, "speed": {}}
    base = None
    for sg in SIGMAS:
        w = run(STD, sigma=sg); res["perturb"][str(sg)] = score(STD, w)
        if sg == 0.0: base = [len(x) for x in w]
        log(name, f"sigma={sg}: WER {res['perturb'][str(sg)]['wer']*100:.2f}%")
    for sp in SPEEDS:
        if sp == 1.0: res["speed"]["1.0"] = dict(res["perturb"]["0.0"], speed_err=0.0); continue
        w = run(STD, speed=sp); r = score(STD, w)
        r["speed_err"] = float(np.mean([abs(len(a) / b * sp - 1) for a, b in zip(w, base)]))
        res["speed"][str(sp)] = r
        log(name, f"speed={sp}: WER {r['wer']*100:.2f}% | speed err {r['speed_err']*100:.1f}%")
    res["long"] = score(LONG, run(LONG))
    log(name, f"long: WER {res['long']['wer']*100:.2f}% del {res['long']['deletions']} ins {res['long']['insertions']}")
    json.dump(res, open(f"/kaggle/working/robust_{name}.json", "w"), indent=1)
    log(name, f"done in {(time.time()-t0)/60:.1f} min")
    del net; torch.cuda.empty_cache()
log("ALL DONE")
''')

code(r"""
# ---------------- run on BOTH GPUs (models split between the two workers) ----------------
import subprocess, sys, time
procs = [subprocess.Popen([sys.executable, "/kaggle/working/robust_worker.py", str(r), "2"],
                          stdout=open(f"/kaggle/working/worker{r}.log", "w"), stderr=subprocess.STDOUT) for r in (0, 1)]
t0 = time.time()
while any(p.poll() is None for p in procs):
    time.sleep(60)
    for r in (0, 1):
        ls = [l for l in open(f"/kaggle/working/worker{r}.log").read().splitlines() if l.startswith("[gpu")]
        if ls: print(f"{(time.time()-t0)/60:5.1f} min", ls[-1])
for r, p in enumerate(procs):
    print(f"===== worker {r} exit {p.returncode} =====\n" + "\n".join(open(f"/kaggle/working/worker{r}.log").read().splitlines()[-15:]))
assert all(p.returncode == 0 for p in procs)
""")

code(r"""
# ---------------- tables + plots for the paper ----------------
import json, glob, os, numpy as np, matplotlib.pyplot as plt
R = {os.path.basename(p)[7:-5]: json.load(open(p)) for p in sorted(glob.glob("/kaggle/working/robust_*.json"))}
names = sorted(R)
out = ["## A. Duration perturbation (WER % / UTMOS)", "| model | " + " | ".join(f"σ={s}" for s in R[names[0]]["perturb"]) + " |",
       "|---|" + "---|" * len(R[names[0]]["perturb"])]
for n in names:
    out.append(f"| {n} | " + " | ".join(f"{v['wer']*100:.2f} / {v['utmos']:.2f}" for v in R[n]["perturb"].values()) + " |")
out += ["", "## B. Speed control (WER % / UTMOS / speed error %)", "| model | " + " | ".join(f"{s}x" for s in R[names[0]]["speed"]) + " |",
        "|---|" + "---|" * len(R[names[0]]["speed"])]
for n in names:
    out.append(f"| {n} | " + " | ".join(f"{v['wer']*100:.2f} / {v['utmos']:.2f} / {v['speed_err']*100:.1f}" for v in R[n]["speed"].values()) + " |")
out += ["", "## C. Long sentences (30–60 words)", "| model | WER % | CER % | UTMOS | skipped words | inserted words | err Q1 | Q2 | Q3 | Q4 |",
        "|---|---|---|---|---|---|---|---|---|---|"]
for n in names:
    L = R[n]["long"]
    out.append(f"| {n} | {L['wer']*100:.2f} | {L['cer']*100:.2f} | {L['utmos']:.2f} | {L['deletions']} | {L['insertions']} | "
               + " | ".join(f"{e*100:.1f}" for e in L["pos_err"]) + " |")
md_txt = "\n".join(out); print(md_txt)
open("/kaggle/working/robustness_tables.md", "w").write(md_txt)
json.dump(R, open("/kaggle/working/robustness_all.json", "w"), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for n in names:
    s = [float(k) for k in R[n]["perturb"]]; ax[0].plot(s, [v["wer"] * 100 for v in R[n]["perturb"].values()], "o-", label=n)
    sp = [float(k) for k in R[n]["speed"]]; ax[1].plot(sp, [v["wer"] * 100 for v in R[n]["speed"].values()], "o-", label=n)
    ax[2].plot([1, 2, 3, 4], [e * 100 for e in R[n]["long"]["pos_err"]], "o-", label=n)
ax[0].set(xlabel="duration noise σ (log-domain)", ylabel="WER %", title="A. duration perturbation")
ax[1].set(xlabel="speed factor", ylabel="WER %", title="B. speed control")
ax[2].set(xlabel="sentence quartile", ylabel="word error %", title="C. long sentences: error vs position")
ax[0].legend(); plt.tight_layout(); plt.savefig("/kaggle/working/robustness.png", dpi=120); plt.show()
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
d = os.path.join(push_dir, SLUG); os.makedirs(d, exist_ok=True)
for t in (os.path.join(d, SLUG + ".ipynb"), os.path.join(HERE, SLUG + ".ipynb")):
    json.dump(nb, open(t, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump({"id": f"{owner}/{SLUG}", "title": SLUG, "code_file": SLUG + ".ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
           "dataset_sources": [f"{owner}/{ds_slug}"], "competition_sources": [], "kernel_sources": [], "model_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
print("built", d)
