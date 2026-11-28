# AshuTTS

A compact non-autoregressive TTS model (**7.5M parameters**) whose length regulator is a **closed-form soft monotone optimal-transport plan (SoftMOT)**. The decoder is OT-CFM (flow matching) and the vocoder is a frozen Vocos (24 kHz). The model trains end to end in 8 hours on 2× NVIDIA T4 (Kaggle).

<p align="center"><img src="samples/alignment_and_softmot_plan.png" width="640" alt="MAS alignment and SoftMOT transport plan"></p>

## Idea in one paragraph
The duration-based length regulator of FastSpeech/Glow-TTS/Matcha is a 1-D monotone optimal-transport plan between text tokens and frames, and its hard form is non-differentiable. SoftMOT replaces it with a closed-form expected OT plan under a logistic perturbation of the token boundaries. The plan is mass-conserving, monotone and differentiable, and it converges to the hard regulator as $\tau\to0$. Training adds:
- a length–rhythm factorisation, which gives exact speed control;
- a boundary-space $W_1$ duration loss, which bounds cumulative drift;
- simplex mixing of MAS and predicted durations, which removes the train–test mismatch.

## Mathematics

### 1. Notation
Text tokens $x_{1:N}$ (characters interspersed with blank tokens) have encoder states $h_n\in\mathbb R^D$. Durations are $d_n\ge0$ (in frames), with boundaries

$$C_n=\sum_{k\le n} d_k,\qquad C_0=0,\qquad S=C_N.$$

The mel target $y$ has $T$ frames, and frame $t$ covers the interval $[t,t+1)$.

### 2. The length regulator is a monotone optimal-transport plan
Let $\mu=\sum_n d_n\delta_n$ be the token masses and $\nu=\sum_t\delta_t$ the unit frame masses, with $S=T$. Placing token mass $n$ on $[C_{n-1},C_n)$ gives the plan

$$\pi^0_{n,t}=\big|[C_{n-1},C_n)\cap[t,t+1)\big|=g_t(C_n)-g_t(C_{n-1}),\qquad g_t(x)=\mathrm{clamp}(x-t,\,0,\,1).$$

This is the comonotone (north-west-corner) coupling. In 1-D it is the optimal transport plan for **every** convex cost $c(|i-j|)$. Rounding $d$ to integers recovers FastSpeech's repeat operator. Its gradient $\partial\pi^0_{n,t}/\partial C_n=\mathbf 1[t\le C_n<t+1]$ touches a single frame, so the hard regulator gives no useful learning signal to durations.

### 3. SoftMOT: a closed-form soft monotone OT plan
Perturb all boundaries by the same logistic noise $\varepsilon\sim\mathrm{Logistic}(0,\tau)$, whose CDF is $\sigma(u/\tau)$, and take the expectation. This gives

$$\boxed{\;\pi^\tau_{n,t}=\phi_t(C_n)-\phi_t(C_{n-1}),\qquad \phi_t(x)=\tau\Big[\mathrm{sp}\Big(\frac{x-t}{\tau}\Big)-\mathrm{sp}\Big(\frac{x-t-1}{\tau}\Big)\Big]\;}$$

where $\mathrm{sp}(z)=\log(1+e^z)$ is softplus. Frame features are

$$\bar h_t=\sum_n\hat\pi_{n,t}h_n,\qquad \hat\pi_{n,t}=\pi^\tau_{n,t}\Big/\sum_m\pi^\tau_{m,t}.$$

The cost is $O(NT)$: one cumulative sum and four softplus terms per entry (`softmot_plan` in `ashutts/common.py`).

**Lemma 1 (logistic ReLU).** $\mathbb E[\max(0,a+\varepsilon)]=\tau\,\mathrm{sp}(a/\tau)$.
*Proof.*

$$\mathbb E[\max(0,Y)]=\int_0^\infty P(Y>u)\,du=\int_0^\infty\sigma\Big(\frac{a-u}{\tau}\Big)du=\tau\Big[-\mathrm{sp}\Big(\frac{a-u}{\tau}\Big)\Big]_0^\infty=\tau\,\mathrm{sp}(a/\tau).\ \blacksquare$$

**Proposition 1 (perturbed-optimiser identity).** $\pi^\tau=\mathbb E_\varepsilon\big[\pi^0(C+\varepsilon\mathbf 1)\big]$, so SoftMOT is an average of *exact* monotone OT plans.
*Proof.* $g_t(x)=\mathrm{ReLU}(x-t)-\mathrm{ReLU}(x-t-1)$. Apply Lemma 1 to each term and use linearity. $\blacksquare$
(A Monte-Carlo check with $4\times10^5$ samples gives a maximum deviation of $7\times10^{-4}$.)

**Proposition 2 (non-negativity and monotonicity).** $\pi^\tau_{n,t}\ge0$, and each token's support is an ordered, contiguous soft interval, so tokens cannot be skipped or repeated.
*Proof.* $\phi_t'(x)=\sigma\big(\frac{x-t}{\tau}\big)-\sigma\big(\frac{x-t-1}{\tau}\big)>0$ and $C_n\ge C_{n-1}$. $\blacksquare$

**Proposition 3 (exact token marginals).** $\sum_{t\in\mathbb Z}\pi^\tau_{n,t}=d_n$ for every $\tau>0$.
*Proof.* Since $\phi_t(x)=\int_t^{t+1}\sigma\big(\frac{x-u}{\tau}\big)du$,

$$\sum_{t\in\mathbb Z}\big[\phi_t(C_n)-\phi_t(C_{n-1})\big]=\int_{\mathbb R}\Big[\sigma\Big(\frac{C_n-u}{\tau}\Big)-\sigma\Big(\frac{C_{n-1}-u}{\tau}\Big)\Big]du=C_n-C_{n-1}=d_n.\ \blacksquare$$

Gaussian upsampling (a softmax over tokens) does **not** have this property: a token's received mass depends on its neighbours.

**Proposition 4 (frame marginals).**

$$\sum_n\pi^\tau_{n,t}=\int_t^{t+1}\Big[\sigma\Big(\frac{S-u}{\tau}\Big)-\sigma\Big(\frac{-u}{\tau}\Big)\Big]du,\qquad 1-\sum_n\pi^\tau_{n,t}\le e^{-t/\tau}+e^{-(S-t-1)/\tau}.$$

Interior frames receive unit mass up to an exponentially small error.

**Proposition 5 (uniform convergence).** $0\le\tau\,\mathrm{sp}(z/\tau)-\mathrm{ReLU}(z)\le\tau\log2$, hence

$$|\phi_t-g_t|\le\tau\log2,\qquad \|\pi^\tau-\pi^0\|_\infty\le2\tau\log2.$$

As $\tau\to0$, SoftMOT tends to the classic length regulator.

**Dense gradient.**

$$\frac{\partial\pi^\tau_{n,t}}{\partial C_n}=\sigma\Big(\frac{C_n-t}{\tau}\Big)-\sigma\Big(\frac{C_n-t-1}{\tau}\Big),\qquad \frac{\partial}{\partial d_k}=\sum_{n\ge k}\frac{\partial}{\partial C_n}.$$

This is a smooth bump about $1+O(\tau)$ frames wide, so the reconstruction loss tells **each boundary** which way to move. During training, $\tau$ is annealed from 1.0 to 0.3 over 30k steps.

### 4. Length–rhythm factorisation (exact speed control)
Write $d=S\cdot p$, where $p\in\Delta^{N-1}$ is the rhythm (a point in the simplex) and $S>0$ is the length. During training, the predicted durations are projected onto the target frame marginal,

$$\tilde d=d\,\frac{T}{S},\qquad \sum_n\tilde d_n=T\ \text{exactly},$$

which is the OT constraint that makes Proposition 4 hold. Length is learned separately:

$$\mathcal L_{len}=(\log S-\log T)^2.$$

At inference, the predicted $d$ is used directly, and $d/\gamma$ gives **exact** global tempo control with speed factor $\gamma$.

### 5. Boundary-space $W_1$ duration loss
Let $C^{\ast}$ be the boundaries from monotonic alignment search (MAS) on the learned aligner, and $\bar d=T/N$. Then

$$\mathcal L_{W_1}=\frac{1}{N\bar d}\sum_n\big|\tilde C_n-C^{\ast}_n\big|.$$

Since $\sum_n|\tilde C_n-C^{\ast}_n|=T\cdot W_1(\tilde\mu,\mu^{\ast})$, this is the 1-Wasserstein distance between the predicted and target duration distributions on the token line. In 1-D, $W_1$ is the $L_1$ distance between CDFs.

**Proposition 6 (alignment-error bound).**

$$\big\|\pi^0(\tilde d)-\pi^0(d^{\ast})\big\|_1\le2\sum_n\big|\tilde C_n-C^{\ast}_n\big|,$$

and the same holds for $\pi^\tau$.
*Proof.* $\sum_t|g_t(a)-g_t(b)|=|a-b|$, because $g_t$ tiles the line with unit-slope pieces; the same holds for $\phi_t$ via Proposition 3. The triangle inequality on $\pi_{n,t}=g_t(C_n)-g_t(C_{n-1})$ then gives the bound. $\blacksquare$

Per-token log-duration MSE controls each $|\Delta d_k|$, but not $|\Delta C_n|\le\sum_{k\le n}|\Delta d_k|$. Small same-sign errors then drift linearly along the utterance, which causes skipped or slurred words late in long sentences. The $W_1$ loss bounds the boundary drift directly.

### 6. Train–inference-consistent decoding (simplex mixing)
The decoder is fed

$$d_{dec}=(1-\alpha)\,d^{\ast}+\alpha\,\tilde d,\qquad \alpha:0\to1\ \text{(steps 4k}\to\text{20k)}.$$

Both terms lie on the polytope $\{d\ge0,\ \sum_n d_n=T\}$, so every mixture is a valid plan with the same frame marginal. After the ramp, the decoder only ever sees **predicted**-duration plans, which is exactly the inference operator. The reconstruction gradient also reaches the durations through the dense gradient above.

### 7. Aligner, prior and flow-matching decoder
- **Aligner (training only, RAD-TTS style).** With text keys $k_n$ and mel queries $q_t$:

  $$\log p(n\mid t)=\log\mathrm{softmax}_n\big(-\beta\,\|q_t-k_n\|^2\big)+\log P_{\mathrm{BB}}(n\mid t),$$

  where $P_{\mathrm{BB}}$ is a beta-binomial prior. The losses are the forward-sum (CTC) loss $\mathcal L_{FS}$ and a binarisation loss $\mathcal L_{bin}=-\sum_{t,n}A^{\ast}_{tn}\log p(n\mid t)/\sum A^{\ast}$, where $A^{\ast}$ is the MAS hard alignment and $d^{\ast}_n=\sum_t A^{\ast}_{tn}$.
- **Prior.** $\mu=W\bar h$ (frame-level mean), trained with $\mathcal L_{prior}=\|\mu-y\|^2$.
- **Decoder: OT conditional flow matching.**

  $$x_s=\big(1-(1-\sigma_{\min})s\big)x_0+s\,y,\qquad u=y-(1-\sigma_{\min})x_0,\qquad \mathcal L_{CFM}=\big\|v_\theta(x_s,s,\mu,\bar h)-u\big\|^2,$$

  with $x_0\sim\mathcal N(0,I)$ and $s\sim U[0,1]$. Inference integrates $\dot x=v_\theta$ with Euler steps from $x_0\sim\mathcal N(0,0.667^2I)$; 10 steps are used in the evaluation.
- **Vocoder.** Pretrained Vocos (24 kHz, 100 mels), frozen. The mels are computed with Vocos's own feature extractor, so there is no feature mismatch.

### 8. Full objective

$$\mathcal L=\mathcal L_{CFM}+\mathcal L_{prior}+\mathcal L_{FS}+\mathcal L_{bin}+\mathcal L_{W_1}+\mathcal L_{len}.$$

There are about 7.5M parameters at inference: the encoder (6 ConvNeXt-1D + 2 Transformer layers, $D=192$), the duration predictor, the $\mu$-projection and the decoder (8 dilated ConvNeXt-1D blocks with FiLM time conditioning, $D=256$). The aligner is discarded after training.

## Results
### IIT-M IndicTTS English (female, ~8 h)
100 held-out utterances; every system trained 8 h on 2×T4 with 10 ODE steps and the same Vocos.

| System | Params | Steps | UTMOS ↑ | WER % ↓ | CER % ↓ | RTF ↓ |
|---|---|---|---|---|---|---|
| Ground truth | – | – | 4.40 | 1.99 | 0.65 | – |
| Vocos copy-synthesis | – | – | 4.17 | 2.29 | 0.75 | – |
| Matcha-TTS (official code, same pipeline) | 18.3M | 75,915 | 4.25 | 2.44 | 0.80 | 0.029 |
| Hard length regulator | 7.5M | 166,995 | 4.26 | 2.67 | 0.87 | 0.014 |
| Gaussian upsampling | 7.5M | 164,677 | 4.26 | 1.83 | 0.60 | 0.012 |
| **AshuTTS (SoftMOT, this model)** | **7.5M** | 162,842 | 4.23 | 2.52 | 0.84 | **0.012** |
| AshuTTS, no simplex mixing | 7.5M | 160,841 | 4.26 | 2.37 | 0.84 | 0.014 |

### LJSpeech-1.1
| System | Params | UTMOS ↑ | WER % ↓ | RTF ↓ |
|---|---|---|---|---|
| Ground truth | – | 4.38 | 4.68 | – |
| Vocos copy-synthesis | – | 3.57 | 4.92 | – |
| Matcha-TTS | 18.3M | 3.55 | 6.36 | 0.022 |
| AshuTTS | 7.5M | 3.37 | 8.34 | 0.009 |

Honest reading:
- The 7.5M model matches the 18.3M Matcha-TTS on IndicTTS at 2.4× lower RTF.
- The upsamplers are statistically tied on UTMOS, and the single-seed WER differences are within noise. Seed repeats and robustness tests (duration perturbation, speed control, long sentences) are in `training/ablations/`.
- On LJSpeech, Vocos copy-synthesis caps both systems, because LJSpeech is 22.05 kHz upsampled to 24 kHz. Matcha leads there.

Raw numbers are in `results/*.json`.

## Audio samples
Generated by the released checkpoint (32 ODE steps, temperature 0.667, seed 0, Vocos 24 kHz). Press ▶ to listen in the browser.

**1. "Hello! This voice was generated by a very small text to speech model."**

<video src="https://github.com/Ashutosh935/AshuTTS/raw/main/samples/video/01_hello.mp4" controls width="640"></video>

**2. "Doctor Sharma said the test results will be ready by tomorrow morning."**

<video src="https://github.com/Ashutosh935/AshuTTS/raw/main/samples/video/02_doctor.mp4" controls width="640"></video>

**3. "The weather today is pleasant, with a light breeze and clear blue skies."**

<video src="https://github.com/Ashutosh935/AshuTTS/raw/main/samples/video/03_weather.mp4" controls width="640"></video>

**4. "Have you ever wondered how a machine can learn to speak so naturally?"**

<video src="https://github.com/Ashutosh935/AshuTTS/raw/main/samples/video/04_question.mp4" controls width="640"></video>

**5. "Thank you for listening, and have a wonderful day ahead." (speed 1.25×, exact speed control)**

<video src="https://github.com/Ashutosh935/AshuTTS/raw/main/samples/video/05_fast_speed_1.25.mp4" controls width="640"></video>

The original 24 kHz WAV files:

| File | Text | Speed |
|---|---|---|
| [01_hello.wav](samples/01_hello.wav) | Hello! This voice was generated by a very small text to speech model. | 1.0 |
| [02_doctor.wav](samples/02_doctor.wav) | Doctor Sharma said the test results will be ready by tomorrow morning. | 1.0 |
| [03_weather.wav](samples/03_weather.wav) | The weather today is pleasant, with a light breeze and clear blue skies. | 1.0 |
| [04_question.wav](samples/04_question.wav) | Have you ever wondered how a machine can learn to speak so naturally? | 1.0 |
| [05_fast_speed_1.25.wav](samples/05_fast_speed_1.25.wav) | Thank you for listening, and have a wonderful day ahead. | 1.25 (exact speed control) |

## Quick start (CPU is fine)
```bash
pip install -r requirements.txt
python inference/speak.py "Hello! This voice was generated by a very small text to speech model."
python inference/speak.py "Faster please." --speed 1.3 --steps 32 --out fast.wav
```
The checkpoint (`ashutts_v1.pt`, 60 MB, from the [v1.0 release](../../releases/tag/v1.0)) downloads automatically on first use. You can also listen inline with `inference/demo.ipynb`.

The released model is single-speaker (Indian-English female voice). It reads lower-cased characters, so write numbers and symbols as words.

## Training (Kaggle 2×T4)
`training/softmot-tts-kaggle.ipynb` is the full pipeline:
- data download and Vocos mels;
- DDP training on both T4s (fp16, EMA, resumable);
- evaluation: UTMOS, Whisper WER/CER, RTF.

`training/ablations/` holds the hard/Gaussian upsamplers, the component ablations (no mixing, MSE duration loss, fixed τ), Matcha-TTS under the identical pipeline, LJSpeech runs, the seed-repeat builder and the robustness evaluation.

## Repository layout
```
ashutts/common.py      model, SoftMOT plan, aligner (RAD-TTS + MAS), OT-CFM decoder, synthesis
checkpoints/               config.json, symbols.json (weights come from the release)
inference/                 speak.py (CLI), demo.ipynb
training/                  Kaggle training notebook + ablations
results/                   evaluation JSONs
samples/                   audio samples, alignment plot
```

## Citation
A paper describing AshuTTS and the SoftMOT length regulator is in preparation. Please cite this repository until then.

## License
MIT for the code. The model was trained on the IIT-M IndicTTS English corpus; check its licence before any non-research use. Vocos (`charactr/vocos-mel-24khz`) is MIT.
