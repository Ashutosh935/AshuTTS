# Extra training seeds for the upsampler comparison, built as COPIES of softmot-tts-kaggle.ipynb (never modified).
# TRAIN_SEED changes model init, noise and batch order only; SEED=1234 (data shuffle -> the fixed 100-clip test split) is unchanged.
# usage: python make_seed_runs.py <push_root> <owner> <upsampler>:<seed> [...]      e.g. softmot:2 gauss:2 hard:2
import json, os, sys, copy
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(os.path.dirname(HERE), "softmot-tts-kaggle.ipynb")
push_root, owner = sys.argv[1:3]
nb0 = json.load(open(SRC, encoding="utf-8"))
for spec in sys.argv[3:]:
    up, seed = spec.split(":"); seed = int(seed)
    reps = [
        ('UPSAMPLER="softmot",', f'UPSAMPLER="{up}",'),
        ('CONFIG["RUN_NAME"] = CONFIG["UPSAMPLER"]\n',
         f'CONFIG["TRAIN_SEED"] = {seed}                                       # SEED-REPEAT RUN (test split unchanged)\n'
         f'CONFIG["RUN_NAME"] = CONFIG["UPSAMPLER"] + "_s{seed}"\n'),
        ("torch.manual_seed(SEED + rank); np.random.seed(SEED + rank)\n",
         'TSEED = SEED + 1000 * CFG.get("TRAIN_SEED", 0)                 # training seed (model init, noise, batch order)\n'
         "torch.manual_seed(TSEED + rank); np.random.seed(TSEED + rank)\n"),
        ("BATCH, SEED + step))", "BATCH, TSEED + step))"),
        ("# SoftMOT-TTS on Kaggle", f"# SoftMOT-TTS SEED REPEAT [{up}, train seed {seed}] on Kaggle"),
    ]
    nb = copy.deepcopy(nb0); done = [0] * len(reps)
    for c in nb["cells"]:
        s = "".join(c["source"])
        for i, (a, b) in enumerate(reps):
            if a in s and a != b: s = s.replace(a, b, 1); done[i] += 1
            elif a == b and a in s: done[i] += 1
        c["source"] = s.splitlines(True)
        if c["cell_type"] == "code": c["outputs"], c["execution_count"] = [], None
    assert all(d == 1 for d in done), (spec, done)
    slug = f"softmot-seed-{up}-s{seed}"; fn = slug + ".ipynb"
    d = os.path.join(push_root, slug); os.makedirs(d, exist_ok=True)
    for t in (os.path.join(d, fn), os.path.join(HERE, fn)):
        json.dump(nb, open(t, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump({"id": f"{owner}/{slug}", "title": slug, "code_file": fn, "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
               "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    print("built", slug, "->", owner)
