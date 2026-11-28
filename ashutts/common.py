# AshuTTS model code (identical to the common.py cell of training/softmot-tts-kaggle.ipynb).
# Shared code: config, data utils, SoftMOT math, model, synthesis. Imported by the notebook and by every DDP rank.
import os, io, math, json, glob
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, numba

CFG = json.load(open(os.environ.get("SOFTMOT_CONFIG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints", "config.json"))))
globals().update(CFG)

# ---------------- data ----------------
def clean_text(t):
    return " ".join(str(t).strip().lower().split())

def load_wav(a):
    import soundfile as sf, librosa
    wav, sr = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"], dtype="float32")
    if wav.ndim > 1: wav = wav.mean(1)
    if sr != SR: wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    wav, _ = librosa.effects.trim(wav, top_db=35)
    peak = np.abs(wav).max()
    if peak > 0: wav = wav / peak * 0.95
    pad = int(0.05 * SR)
    return np.pad(wav, (pad, pad)).astype(np.float32)

def prep_row(args):                     # runs in a CPU worker pool
    text, audio = args
    t = clean_text(text)
    if len(t) < 2: return None
    try: wav = load_wav(audio)
    except Exception: return None
    if not (MIN_SEC <= len(wav) / SR <= MAX_SEC): return None
    return t, wav

def text_to_ids(t, sym2id):             # blank-interspersed characters: <b> c1 <b> c2 ... <b>
    out = [1]
    for c in clean_text(t): out += [sym2id.get(c, 2), 1]
    return out

def find_resume():
    if RESUME_PATH and os.path.exists(RESUME_PATH): return RESUME_PATH
    if not AUTO_RESUME: return None
    best, best_step = None, -1
    for p in glob.glob(f"/kaggle/input/**/softmot_tts_{RUN_NAME}/ckpt.pt", recursive=True):
        try: s = torch.load(p, map_location="cpu", weights_only=False)["step"]
        except Exception: continue
        if s > best_step: best, best_step = p, s
    return best

# ---------------- SoftMOT and baselines ----------------
def softmot_plan(d, T, tau):
    # pi[n,t] = phi_t(C_n) - phi_t(C_{n-1}),  phi_t(x) = tau*[sp((x-t)/tau) - sp((x-t-1)/tau)]
    d = d.float()
    C = F.pad(torch.cumsum(d, 1), (1, 0))
    x = C[:, :, None] - torch.arange(T, device=d.device, dtype=torch.float32)[None, None]
    P = tau * (F.softplus(x / tau) - F.softplus((x - 1) / tau))
    return P[:, 1:] - P[:, :-1]

def hard_plan(d, T):
    C = F.pad(torch.cumsum(d.float(), 1), (1, 0))
    P = (C[:, :, None] - torch.arange(T, device=d.device, dtype=torch.float32)[None, None]).clamp(0, 1)
    return P[:, 1:] - P[:, :-1]

def gauss_plan(d, tmask, T, sigma=None):
    sigma = sigma or GAUSS_SIGMA
    d = d.float(); c = torch.cumsum(d, 1) - d / 2
    t = torch.arange(T, device=d.device, dtype=torch.float32)[None, None] + 0.5
    logits = (-(t - c[:, :, None]) ** 2 / (2 * sigma ** 2)).masked_fill(~tmask[:, :, None], -1e9)
    return torch.softmax(logits, 1)

def make_plan(d, tmask, T, tau):
    if UPSAMPLER == "softmot": return softmot_plan(d, T, tau)
    if UPSAMPLER == "hard": return hard_plan(d, T)
    return gauss_plan(d, tmask, T)

def upsample(h, pi):
    return torch.bmm(h.float(), pi / pi.sum(1, keepdim=True).clamp_min(1e-4))

def tau_at(s):    return TAU_END + (TAU_START - TAU_END) * max(0.0, 1 - s / TAU_STEPS)
def mix_alpha(s): return float(np.clip((s - MIX_START) / max(1, MIX_END - MIX_START), 0, 1))

# ---------------- alignment learning (RAD-TTS style) ----------------
def beta_binomial_logprior(tl, ml, N, T, scale=1.0):
    n = (tl - 1).float()[:, None, None]
    k = torch.arange(N, device=tl.device, dtype=torch.float32)[None, None, :]
    i = torch.arange(1, T + 1, device=tl.device, dtype=torch.float32)[None, :, None]
    a = scale * i
    b = (scale * (ml.float()[:, None, None] + 1 - i)).clamp_min(1e-3)
    nk = (n - k).clamp_min(0); lg = torch.lgamma
    lp = (lg(n + 1) - lg(k + 1) - lg(nk + 1)) + (lg(k + a) + lg(nk + b) - lg(n + a + b)) - (lg(a) + lg(b) - lg(a + b))
    valid = (k <= n) & (i <= ml[:, None, None].float())
    return lp.masked_fill(~valid, -1e4)

def forward_sum_loss(logp, tl, ml, blank_logprob=-1.0):
    B, T, N = logp.shape
    lp = F.pad(logp, (1, 0), value=blank_logprob)
    valid = torch.arange(N + 1, device=logp.device)[None, None] <= tl[:, None, None]
    lp = F.log_softmax(lp.masked_fill(~valid, -1e4), -1).transpose(0, 1)
    tgt = torch.arange(1, N + 1, device=logp.device)[None].expand(B, -1)
    return F.ctc_loss(lp, tgt, ml, tl, blank=0, reduction="mean", zero_infinity=True)

@numba.njit(parallel=True)
def _mas_batch(lp, tls, mls, out):
    for b in numba.prange(lp.shape[0]):
        T, N = mls[b], tls[b]
        v = np.full((T, N), -1e9, dtype=np.float32)
        v[0, 0] = lp[b, 0, 0]
        for t in range(1, T):
            for n in range(min(N, t + 1)):
                best = v[t - 1, n]
                if n > 0 and v[t - 1, n - 1] > best: best = v[t - 1, n - 1]
                v[t, n] = lp[b, t, n] + best
        n = N - 1
        for t in range(T - 1, -1, -1):
            out[b, t, n] = 1.0
            if t > 0 and n > 0 and (n == t or v[t - 1, n - 1] > v[t - 1, n]): n -= 1

def mas_batch(logp, tl, ml):
    lp = logp.detach().float().cpu().numpy()
    out = np.zeros_like(lp)
    _mas_batch(lp, tl.cpu().numpy().astype(np.int64), ml.cpu().numpy().astype(np.int64), out)
    return torch.from_numpy(out).to(logp.device, non_blocking=True)

# ---------------- model ----------------
class ConvNeXt1d(nn.Module):
    def __init__(self, c, k=7, mult=4, cond=0, dil=1, p=0.0, ls=0.1):
        super().__init__()
        self.dw = nn.Conv1d(c, c, k, padding=dil * (k // 2), dilation=dil, groups=c)
        self.norm = nn.LayerNorm(c)
        self.film = nn.Linear(cond, 2 * c) if cond else None
        if self.film is not None: nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.pw1, self.pw2 = nn.Linear(c, c * mult), nn.Linear(c * mult, c)
        self.gamma = nn.Parameter(ls * torch.ones(c)); self.drop = nn.Dropout(p)
    def forward(self, x, m, cond=None):
        y = self.norm(self.dw(x * m).transpose(1, 2))
        if self.film is not None:
            s, b = self.film(cond).unsqueeze(1).chunk(2, -1); y = y * (1 + s) + b
        y = self.pw2(self.drop(F.gelu(self.pw1(y))))
        return (x + (self.gamma * y).transpose(1, 2)) * m

class TextEncoder(nn.Module):
    def __init__(self, n_sym):
        super().__init__()
        self.emb = nn.Embedding(n_sym, D_ENC, padding_idx=0); nn.init.normal_(self.emb.weight, 0, D_ENC ** -0.5)
        self.convs = nn.ModuleList([ConvNeXt1d(D_ENC, 5, 4, p=0.1) for _ in range(N_ENC)])
        layer = nn.TransformerEncoderLayer(D_ENC, 2, 4 * D_ENC, 0.1, batch_first=True, norm_first=True)
        self.att = nn.TransformerEncoder(layer, N_ATT, enable_nested_tensor=False)
    def forward(self, text, tmask):
        m = tmask[:, None].float(); e = self.emb(text).transpose(1, 2) * m; x = e
        for b in self.convs: x = b(x, m)
        x = self.att(x.transpose(1, 2), src_key_padding_mask=~tmask).transpose(1, 2) * m
        return e, x

class DurationPredictor(nn.Module):
    def __init__(self, c=None, h=256):
        super().__init__(); c = c or D_ENC
        self.c1, self.c2 = nn.Conv1d(c, h, 3, padding=1), nn.Conv1d(h, h, 3, padding=1)
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.out = nn.Conv1d(h, 1, 1); nn.init.zeros_(self.out.weight); nn.init.constant_(self.out.bias, math.log(INIT_DUR))
    def forward(self, x, m):
        x = F.dropout(self.n1(F.relu(self.c1(x * m)).transpose(1, 2)).transpose(1, 2), 0.1, self.training)
        x = F.dropout(self.n2(F.relu(self.c2(x * m)).transpose(1, 2)).transpose(1, 2), 0.1, self.training)
        return self.out(x * m).squeeze(1)

class Aligner(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Sequential(nn.Conv1d(D_ENC, 2 * D_ENC, 3, padding=1), nn.ReLU(), nn.Conv1d(2 * D_ENC, ALIGN_DIM, 1))
        self.query = nn.Sequential(nn.Conv1d(N_MELS, 2 * N_MELS, 3, padding=1), nn.ReLU(), nn.Conv1d(2 * N_MELS, N_MELS, 1),
                                   nn.ReLU(), nn.Conv1d(N_MELS, ALIGN_DIM, 1))
    def forward(self, e, mel, tmask, logprior):
        k = self.key(e).float().transpose(1, 2); q = self.query(mel).float().transpose(1, 2)
        dist = (q * q).sum(-1, keepdim=True) + (k * k).sum(-1)[:, None] - 2 * torch.bmm(q, k.transpose(1, 2))
        logits = (-ALIGN_TEMP * dist).masked_fill(~tmask[:, None], -1e4)
        logp = (F.log_softmax(logits, -1) + logprior).masked_fill(~tmask[:, None], -1e4)
        return logp, torch.softmax(logp, -1)

def timestep_embedding(t, dim=128):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = 1000 * t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)

class CFMDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256))
        self.inp = nn.Conv1d(2 * N_MELS + D_ENC, D_DEC, 1)
        dils = [1, 2, 4, 1, 2, 4, 1, 1]
        self.blocks = nn.ModuleList([ConvNeXt1d(D_DEC, 7, 3, cond=256, dil=dils[i % 8], ls=1.0 / N_DEC) for i in range(N_DEC)])
        self.norm = nn.LayerNorm(D_DEC); self.out = nn.Conv1d(D_DEC, N_MELS, 1)
    def forward(self, x, t, mu, hup, fm):
        te = self.t_mlp(timestep_embedding(t))
        y = self.inp(torch.cat([x, mu, hup], 1)) * fm
        for b in self.blocks: y = b(y, fm, te)
        return self.out(self.norm(y.transpose(1, 2)).transpose(1, 2)) * fm

class SoftMOTTTS(nn.Module):
    def __init__(self, n_sym):
        super().__init__()
        self.enc, self.dp, self.aligner = TextEncoder(n_sym), DurationPredictor(), Aligner()
        self.mu_proj, self.dec = nn.Conv1d(D_ENC, N_MELS, 1), CFMDecoder()

    def forward(self, text, tl, mel, ml, step, amp=True):
        # full training objective; called through DDP so gradients are synchronised across GPUs
        dev = text.device; B, N = text.shape; T = mel.shape[1]
        tmask = torch.arange(N, device=dev)[None] < tl[:, None]
        fmask = torch.arange(T, device=dev)[None] < ml[:, None]
        tm, fm = tmask[:, None].float(), fmask[:, None].float()
        x1 = mel.transpose(1, 2)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            e, h = self.enc(text, tmask)
            logd = self.dp(h.detach(), tm)
        e, h, logd = e.float(), h.float(), logd.float()
        logp, attn = self.aligner(e, x1, tmask, beta_binomial_logprior(tl, ml, N, T))
        l_fs = forward_sum_loss(logp, tl, ml)
        A = mas_batch(logp, tl, ml)
        d_mas = A.sum(1)
        l_bin = (-(A * torch.log(attn.clamp_min(1e-8))).sum() / A.sum()) if step >= BIN_START else attn.sum() * 0
        d_pred = torch.exp(logd.clamp(-5, 5)) * tm[:, 0]
        if UPSAMPLER == "softmot":
            S = d_pred.sum(1)
            d_t = d_pred * (ml.float() / S)[:, None]                                    # length-rhythm factorisation
            dbar = ml.float() / tl.float()
            l_w1 = ((torch.cumsum(d_t, 1) - torch.cumsum(d_mas, 1)).abs() * tm[:, 0]).sum(1) / tl.float() / dbar
            l_dur = l_w1.mean() + ((S.log() - ml.float().log()) ** 2).mean()
            a = mix_alpha(step)
            d_dec = (1 - a) * d_mas + a * (d_t if RECON_TO_DUR else d_t.detach())      # simplex mixing
            pi = softmot_plan(d_dec, T, tau_at(step))
        else:
            l_dur = (((logd - torch.log(d_mas.clamp_min(1e-3))) ** 2) * tm[:, 0]).sum() / tm.sum()
            pi = hard_plan(d_mas, T) if UPSAMPLER == "hard" else gauss_plan(d_mas, tmask, T)
        hup = upsample(h, pi) * fm
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            mu = self.mu_proj(hup) * fm
            t = torch.rand(B, device=dev); tt = t[:, None, None]
            x0 = torch.randn_like(x1)
            y = (1 - (1 - SIGMA_MIN) * tt) * x0 + tt * x1
            u = x1 - (1 - SIGMA_MIN) * x0
            v = self.dec(y, t, mu, hup, fm)
        den = fm.sum() * N_MELS
        l_cfm = (((v.float() - u) ** 2) * fm).sum() / den
        l_prior = (((mu.float() - x1) ** 2) * fm).sum() / den
        loss = l_cfm + l_prior + W_FS * l_fs + W_BIN * l_bin + W_DUR * l_dur
        parts = torch.stack([loss, l_cfm, l_prior, l_fs, l_bin, l_dur]).detach()
        return loss, parts, A, pi

    @torch.no_grad()
    def infer(self, ids, steps=None, temp=None, speed=1.0):
        steps, temp = steps or ODE_STEPS, TEMP if temp is None else temp
        dev = ids.device; N = ids.shape[1]
        tmask = torch.ones(1, N, dtype=torch.bool, device=dev); tm = tmask[:, None].float()
        e, h = self.enc(ids, tmask)
        d = torch.exp(self.dp(h, tm).float().clamp(-5, 5)) / speed
        if UPSAMPLER == "hard": d = torch.round(d)
        T = max(int(math.ceil(d.sum().item())), 1)
        pi = make_plan(d, tmask, T, TAU_END)
        hup = upsample(h.float(), pi); fm = torch.ones(1, 1, T, device=dev)
        mu = self.mu_proj(hup)
        x = torch.randn(1, N_MELS, T, device=dev) * temp
        for i in range(steps):
            x = x + self.dec(x, torch.full((1,), i / steps, device=dev), mu, hup, fm) / steps
        return x, pi

LOSS_NAMES = ["loss", "cfm", "prior", "fs", "bin", "dur"]

def synthesize(net, vocos, text, sym2id, mel_mean, mel_std, **kw):
    net.eval()
    dev = next(net.parameters()).device
    x, pi = net.infer(torch.tensor([text_to_ids(text, sym2id)], device=dev), **kw)
    mel = x * mel_std + mel_mean
    with torch.no_grad():
        wav = vocos.decode(mel).squeeze().float().cpu().numpy()
    return wav, mel[0].cpu().numpy(), pi[0].cpu().numpy()

def inference_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("aligner."))