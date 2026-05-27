import os, sys, math, glob, argparse, unicodedata, csv
from collections import defaultdict, Counter
import numpy as np

BUCKET_SHORT  = ["B1", "B2", "B3", "B4", "B5"]
BUCKET_LABELS = ["B1(1-5)", "B2(6-10)", "B3(11-15)", "B4(16-20)", "B5(21+)"]
K             = 5
POWER_P       = 2
GAMMA         = 4.0
EPS           = 1e-9
EPS_FLOOR     = 1e-3
MIN_STABLE    = 20
N_BOOT        = 2000
SIG_ALPHA     = 0.05

SSC_ADAPT_COMPLEX  = {0: 1.0, 1: 1.0, 2: 1.5, 3: 2.5, 4: 2.5}
SSC_ADAPT_ANALYTIC = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
SSC_ADAPT = SSC_ADAPT_COMPLEX
COMPLEX_TARGET_PAIRS = {"san-hin", "san_hin", "sa-hi", "sa_hi"}

def get_ssc_adapt(lang_pair):
    lp = str(lang_pair).lower().replace("/", "-")
    return SSC_ADAPT_COMPLEX if lp in COMPLEX_TARGET_PAIRS else SSC_ADAPT_ANALYTIC


def tokenize(t):
    return [x for x in t.strip().split() if x]

def char_list(t):
    return list(unicodedata.normalize("NFC", t.strip()))


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))

def sentence_bleu(hyp_tok, ref_tok, max_n=4, smooth=1.0):
    if not hyp_tok or not ref_tok:
        return 0.0
    bp = math.exp(1 - len(ref_tok) / len(hyp_tok)) if len(hyp_tok) < len(ref_tok) else 1.0
    log_sum = 0.0
    for n in range(1, max_n + 1):
        h_ng = _ngrams(hyp_tok, n)
        r_ng = _ngrams(ref_tok, n)
        clip = sum(min(c, r_ng[ng]) for ng, c in h_ng.items())
        total = max(len(hyp_tok) - n + 1, 0)
        prec = (clip + smooth) / (total + smooth) if total > 0 else 0.0
        if prec > 0:
            log_sum += math.log(prec) / max_n
    return bp * math.exp(log_sum)

def corpus_bleu(pairs):
    if not pairs: return 0.0
    return float(np.mean([sentence_bleu(tokenize(h), tokenize(r))
                          for h, r in pairs]))


def _char_ngrams(text, n):
    s = text.replace(" ", "")
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))

def sentence_chrf(hyp, ref, max_n=6, beta=2.0):
    if not hyp.strip() or not ref.strip():
        return 0.0
    precs = []
    recs  = []
    for n in range(1, max_n + 1):
        h_ng = _char_ngrams(hyp, n)
        r_ng = _char_ngrams(ref, n)
        match = sum(min(c, r_ng[ng]) for ng, c in h_ng.items())
        p = match / sum(h_ng.values()) if h_ng else 0.0
        r = match / sum(r_ng.values()) if r_ng else 0.0
        precs.append(p)
        recs.append(r)
    P = float(np.mean(precs))
    R = float(np.mean(recs))
    if P + R < EPS:
        return 0.0
    return (1 + beta ** 2) * P * R / (beta ** 2 * P + R)

def corpus_chrf(pairs):
    if not pairs: return 0.0
    return float(np.mean([sentence_chrf(h, r) for h, r in pairs]))


_PW = [1.0, 0.75, 0.5, 0.25]

def pfd(hyp, ref):
    n = len(ref)
    if n == 0: return 0.0
    hb = defaultdict(int)
    for t in hyp: hb[t] += 1
    num = den = 0.0
    for q, w in enumerate(_PW):
        s = ref[(q * n) // 4 : ((q + 1) * n) // 4 if q < 3 else n]
        if not s: continue
        sb = defaultdict(int)
        for t in s: sb[t] += 1
        num += w * sum(min(sb[t], hb[t]) for t in sb) / len(s)
        den += w
    return num / den if den else 0.0

def ngset(tok, n):
    return (set(tuple(tok[i : i + n]) for i in range(len(tok) - n + 1))
            if len(tok) >= n else set())

def ssc(hyp, ref, bidx):
    n    = {0: 3, 1: 3, 2: 2, 3: 1, 4: 1}[bidx]
    L    = len(ref)
    if L == 0: return 0.0
    segs = [ref[: L // 3], ref[L // 3 : 2 * L // 3], ref[2 * L // 3 :]]
    hng  = ngset(hyp, n)
    covs = []
    for seg in segs:
        sng = ngset(seg, n)
        if sng:   covs.append(len(sng & hng) / len(sng))
        elif seg: covs.append(len(set(seg) & set(hyp)) / len(set(seg)))
        else:     covs.append(0.0)
    return float(np.mean(covs))

def lev(a, b):
    m, n = len(a), len(b)
    if m == 0: return n
    if n == 0: return m
    p = list(range(n + 1))
    for i in range(1, m + 1):
        c = [i] + [0] * n
        for j in range(1, n + 1):
            c[j] = min(p[j] + 1, c[j - 1] + 1,
                       p[j - 1] + (0 if a[i - 1] == b[j - 1] else 1))
        p = c
    return p[n]

def msd(hyp_r, ref_r):
    r = char_list(ref_r)
    if not r: return 0.0
    return max(0.0, 1.0 - lev(char_list(hyp_r), r) / len(r))

def adaptive_weights(pl, sl, ml):
    if len(pl) < MIN_STABLE: return 1.0, 1.0, 1.0
    def sd(v): return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    sds = [sd(pl), sd(sl), sd(ml)]; tot = sum(sds)
    if tot < EPS: return 1.0, 1.0, 1.0
    return 3 * sds[0] / tot, 3 * sds[1] / tot, 3 * sds[2] / tot

def harm(p, s, m, w1, w2, w3):
    d = w1 / (p + EPS) + w2 / (s + EPS) + w3 / (m + EPS)
    return float(min(1.0, max(0.0, 3.0 / d)))

def dsp_pcs(G):
    be_raw = float(np.polyfit([1, 2, 3], G[:3], 1)[0])
    bl_raw = float(np.polyfit([3, 4, 5], G[2:], 1)[0])
    be = float(np.clip(be_raw / (float(np.mean(G[:3])) + EPS), -1, 1))
    bl = float(np.clip(bl_raw / (float(np.mean(G[2:])) + EPS), -1, 1))
    pcs = math.exp(-GAMMA * abs(be)) * math.exp(-GAMMA * abs(bl))
    return pcs, be, bl

def deg_class(be, bl):
    if   be <  -0.05 and bl <  -0.02: return "MONOTONE"
    elif be <  -0.05:                  return "EARLY"
    elif bl <  -0.02:                  return "LATE"
    elif be >   0.05 or  bl >  0.02:  return "IMPROVING"
    else:                              return "FLAT"

def compute_grad(bucket_lists, ssc_adapt_table=None):
    if ssc_adapt_table is None:
        ssc_adapt_table = SSC_ADAPT_ANALYTIC
    bd = []; gs = []
    for k, pairs in enumerate(bucket_lists):
        if not pairs:
            bd.append({"n": 0, "pfd": 0.0, "ssc": 0.0, "msd": 0.0,
                       "w1": 1.0, "w2": 1.0, "w3": 1.0, "G": 0.0})
            gs.append(0.0); continue
        pl  = [pfd(tokenize(h), tokenize(r)) for _, h, r in pairs]
        sl_ = [min(1.0, ssc(tokenize(h), tokenize(r), k) * ssc_adapt_table[k])
               for _, h, r in pairs]
        ml  = [msd(h, r) for _, h, r in pairs]
        w1, w2, w3 = adaptive_weights(pl, sl_, ml)
        pv = float(np.mean(pl)); sv = float(np.mean(sl_)); mv = float(np.mean(ml))
        g  = harm(pv, sv, mv, w1, w2, w3)
        bd.append({"n": len(pairs), "pfd": round(pv, 4), "ssc": round(sv, 4),
                   "msd": round(mv, 4), "w1": round(w1, 4),
                   "w2": round(w2, 4), "w3": round(w3, 4), "G": round(g, 6)})
        gs.append(g)
    active = [g for g, b in zip(gs, bd) if b["n"] > 0]
    if not active:
        return 0.0, bd, gs, {}
    pm_      = float((np.mean([v ** POWER_P for v in active])) ** (1 / POWER_P))
    dsp_, be, bl = dsp_pcs(gs)
    fl       = max(float(min(g for g, b in zip(gs, bd)
                             if b["n"] >= max(1, MIN_STABLE // 4))), EPS_FLOOR)
    grad     = (pm_ * dsp_ * fl) ** (1 / 3)
    active_pairs = [(g, b) for g, b in zip(gs, bd) if b["n"] > 0]
    lsi_val = 0.0
    if len(active_pairs) >= 2:
        g1 = active_pairs[0][0]; g5 = active_pairs[-1][0]
        lsi_val = (g5 - g1) / max(abs(g5), abs(g1), EPS)
    return round(grad, 6), bd, [round(g, 6) for g in gs], {
        "pm": round(pm_, 4), "dsp": round(dsp_, 4), "floor": round(fl, 4),
        "be": round(be, 4),  "bl": round(bl, 4),   "lsi": round(lsi_val, 4),
        "profile_class": deg_class(be, bl)}


def sentence_grad(hyp, ref, bidx, ssc_adapt_table=None):
    if ssc_adapt_table is None:
        ssc_adapt_table = SSC_ADAPT_ANALYTIC
    ht = tokenize(hyp); rt = tokenize(ref)
    p  = pfd(ht, rt)
    s  = min(1.0, ssc(ht, rt, bidx) * ssc_adapt_table[bidx])
    m  = msd(hyp, ref)
    g  = harm(p, s, m, 1.0, 1.0, 1.0)
    return g

def all_sentence_scores(bucket_lists, ssc_adapt_table=None):
    if ssc_adapt_table is None:
        ssc_adapt_table = SSC_ADAPT_ANALYTIC
    out = []
    for k, pairs in enumerate(bucket_lists):
        for _, h, r in pairs:
            out.append((k, sentence_grad(h, r, k, ssc_adapt_table)))
    return out


def bootstrap_diff(scores_a, scores_b, n_boot=N_BOOT, rng_seed=42):
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)
    n = len(a)
    obs = float(np.mean(a) - np.mean(b))
    rng = np.random.default_rng(rng_seed)
    mu  = (np.mean(a) + np.mean(b)) / 2
    a0  = a - np.mean(a) + mu
    b0  = b - np.mean(b) + mu
    count = 0
    diffs = []
    for _ in range(n_boot):
        idx   = rng.integers(0, n, size=n)
        da    = float(np.mean(a0[idx]) - np.mean(b0[idx]))
        diffs.append(da)
        if abs(da) >= abs(obs):
            count += 1
    p_val = count / n_boot
    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    return obs, p_val, ci_lo, ci_hi

def wilcoxon_sign_rank(scores_a, scores_b):
    diffs = [a - b for a, b in zip(scores_a, scores_b) if a != b]
    n = len(diffs)
    if n < 4:
        return float("nan"), float("nan")
    abs_d  = sorted(enumerate(diffs), key=lambda x: abs(x[1]))
    ranks  = {i: r + 1 for r, (i, _) in enumerate(abs_d)}
    W_plus  = sum(ranks[i] for i, d in enumerate(diffs) if d > 0)
    W_minus = sum(ranks[i] for i, d in enumerate(diffs) if d < 0)
    W = min(W_plus, W_minus)
    mu_w  = n * (n + 1) / 4
    sig_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    if sig_w < EPS: return W, float("nan")
    z = (W - mu_w) / sig_w
    p = 2 * (1 - _norm_cdf(abs(z)))
    return W, p

def _norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def rank_dict(scores):
    return {s: i + 1 for i, s in enumerate(
        sorted(scores, key=scores.get, reverse=True))}

def spearman_rho(x, y):
    n = len(x)
    if n < 2: return 0.0, 1.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    d2 = float(np.sum((rx - ry) ** 2))
    rho = 1.0 - 6.0 * d2 / (n * (n ** 2 - 1))
    if abs(rho) >= 1.0 - EPS: return rho, 0.0
    t   = rho * math.sqrt(n - 2) / math.sqrt(1 - rho ** 2)
    p   = 2 * (1 - _norm_cdf(abs(t))) if n > 10 else float("nan")
    return rho, p

def kendall_tau(ranks_a, ranks_b):
    systems = list(ranks_a.keys())
    conc = disc = 0
    n = len(systems)
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = systems[i], systems[j]
            sa = ranks_a[si] - ranks_a[sj]
            sb = ranks_b[si] - ranks_b[sj]
            if sa * sb > 0:   conc += 1
            elif sa * sb < 0: disc += 1
    total = n * (n - 1) // 2
    tau = (conc - disc) / total if total > 0 else 0.0
    return tau


def read_bx_csv(fp):
    rows = []
    with open(fp, encoding="utf-8") as f:
        first_line = f.readline(); f.seek(0)
        sep = "\t" if first_line.count("\t") >= first_line.count(",") else ","
        reader = csv.reader(f, delimiter=sep)
        col_ref = col_hyp = col_slen = None
        for lnum, parts in enumerate(reader):
            parts = [p.strip() for p in parts]
            if lnum == 0:
                lower = [h.lower() for h in parts]
                try:
                    col_ref  = lower.index("ref")
                    col_hyp  = lower.index("hyp")
                    col_slen = lower.index("src_len")
                    continue
                except ValueError:
                    try:
                        int(parts[0])
                        col_slen, col_ref, col_hyp = 0, 1, 2
                    except (ValueError, IndexError):
                        continue
            if col_ref is None or len(parts) <= max(col_ref, col_hyp, col_slen):
                continue
            try: sl = int(parts[col_slen])
            except ValueError: continue
            rows.append((sl, parts[col_hyp], parts[col_ref]))
    return rows

def load_model_buckets(model_dir, model_name):
    buckets = []
    for b in range(1, K + 1):
        matches  = glob.glob(os.path.join(model_dir, f"*_B{b}.csv"))
        matches += glob.glob(os.path.join(model_dir, f"*_b{b}.csv"))
        matches += glob.glob(os.path.join(model_dir, f"*_B{b}.tsv"))
        matches += glob.glob(os.path.join(model_dir, f"*_b{b}.tsv"))
        if not matches:
            for ext in (".csv", ".tsv"):
                exact = os.path.join(model_dir, f"{model_name}_B{b}{ext}")
                if os.path.exists(exact):
                    matches = [exact]
                    break
        if not matches:
            buckets.append([])
        else:
            buckets.append(read_bx_csv(matches[0]))
    return buckets

def discover_models(root, lang_pair_filter=None, split_filter=None):
    entries = []
    for lp in sorted(os.listdir(root)):
        if lang_pair_filter and lp != lang_pair_filter: continue
        lp_path = os.path.join(root, lp)
        if not os.path.isdir(lp_path): continue
        for sp in sorted(os.listdir(lp_path)):
            if split_filter and sp != split_filter: continue
            sp_path = os.path.join(lp_path, sp)
            if not os.path.isdir(sp_path): continue
            for model in sorted(os.listdir(sp_path)):
                model_path = os.path.join(sp_path, model)
                if not os.path.isdir(model_path): continue
                if glob.glob(os.path.join(model_path, "*_B?.csv")):
                    entries.append((lp, sp, model, model_path))
    return entries


SEP  = "─" * 136
SEP2 = "═" * 136

def sig_marker(p):
    if p != p: return "   "
    if p < 0.001: return "***"
    if p < 0.01:  return "** "
    if p < 0.05:  return "*  "
    return "   "

def _get_bucket_pairs(sys_name, bd, system_results):
    return []

def build_full_report(lang_pair, split, sys_order, grad_scores,
                      bleu_total, chrf_total, bleu_bucket, chrf_bucket,
                      system_results, system_buckets, ssc_adapt_table=None):
    if ssc_adapt_table is None:
        ssc_adapt_table = SSC_ADAPT_ANALYTIC
    lines = []
    A = lines.append
    n = len(sys_order)

    A(SEP2)
    A(f"  GRAD-v3 STATISTICAL ANALYSIS  |  Lang-pair: {lang_pair.upper()}"
      f"  |  Split: {split}  |  Systems: {n}")
    A(SEP2)

    A("")
    A("  TABLE 1 — SCORE OVERVIEW  (GRAD-v3, BLEU, chrF, LSI)")
    A(SEP)
    A(f"  {'Rk':>3}  {'System':<18}  {'GRAD-v3':>9}  {'PCS':>7}  "
      f"{'LSI':>7}  {'Profile':<11}  {'BLEU':>8}  {'chrF':>8}  "
      f"{'GRAD_rk':>8}  {'BLEU_rk':>8}  {'chrF_rk':>8}")
    A(f"  {'-'*105}")
    bleu_ranks = rank_dict(bleu_total)
    chrf_ranks = rank_dict(chrf_total)
    grad_ranks = rank_dict(grad_scores)
    for rk, s in enumerate(sys_order, 1):
        meta = system_results[s][3]
        lsi_v = meta.get("lsi", 0.0)
        pcs_v = meta.get("dsp", 0.0)
        prof  = meta.get("profile_class", "N/A")
        A(f"  {rk:>3}  {s:<18}  {grad_scores[s]:>9.6f}  {pcs_v:>7.4f}  "
          f"{lsi_v:>+7.4f}  {prof:<11}  "
          f"{bleu_total[s]:>8.4f}  {chrf_total[s]:>8.4f}  "
          f"{grad_ranks[s]:>8}  {bleu_ranks[s]:>8}  {chrf_ranks[s]:>8}")
    A(SEP)
    A(f"  LSI = (G_last − G_first)/max(|G_last|,|G_first|)  "
      f"| +1=IMPROVING  0=FLAT  −1=DEGRADING")
    A(SEP)

    A("")
    A("  TABLE 2 — BLEU PER BUCKET")
    A(SEP)
    bl_head = "  ".join(f"{b:>10}" for b in BUCKET_LABELS)
    A(f"  {'System':<18}  {bl_head}  {'Total':>10}")
    A(f"  {'-'*105}")
    for s in sys_order:
        vals = "  ".join(f"{bleu_bucket[s][k]:>10.4f}" for k in range(K))
        A(f"  {s:<18}  {vals}  {bleu_total[s]:>10.4f}")
    A(SEP)

    A("")
    A("  TABLE 3 — chrF PER BUCKET")
    A(SEP)
    A(f"  {'System':<18}  {bl_head}  {'Total':>10}")
    A(f"  {'-'*105}")
    for s in sys_order:
        vals = "  ".join(f"{chrf_bucket[s][k]:>10.4f}" for k in range(K))
        A(f"  {s:<18}  {vals}  {chrf_total[s]:>10.4f}")
    A(SEP)

    A("")
    A("  TABLE 4 — RANK CORRELATIONS  (GRAD-v3 vs BLEU / chrF)")
    A(SEP)

    grad_v = [grad_scores[s] for s in sys_order]
    bleu_v = [bleu_total[s]  for s in sys_order]
    chrf_v = [chrf_total[s]  for s in sys_order]

    rho_gb, p_gb = spearman_rho(grad_v, bleu_v)
    rho_gc, p_gc = spearman_rho(grad_v, chrf_v)
    rho_bc, p_bc = spearman_rho(bleu_v, chrf_v)
    tau_gb = kendall_tau(grad_ranks, bleu_ranks)
    tau_gc = kendall_tau(grad_ranks, chrf_ranks)
    tau_bc = kendall_tau(bleu_ranks, chrf_ranks)

    A(f"  {'Pair':<26}  {'Spearman ρ':>12}  {'p-value':>10}  "
      f"{'Sig':>5}  {'Kendall τ':>11}")
    A(f"  {'-'*75}")
    A(f"  {'GRAD-v3 vs BLEU':<26}  {rho_gb:>12.4f}  "
      f"{p_gb:>10.4f}  {sig_marker(p_gb):>5}  {tau_gb:>11.4f}")
    A(f"  {'GRAD-v3 vs chrF':<26}  {rho_gc:>12.4f}  "
      f"{p_gc:>10.4f}  {sig_marker(p_gc):>5}  {tau_gc:>11.4f}")
    A(f"  {'BLEU vs chrF':<26}  {rho_bc:>12.4f}  "
      f"{p_bc:>10.4f}  {sig_marker(p_bc):>5}  {tau_bc:>11.4f}")
    A(SEP)
    A(f"  Significance: * p<0.05   ** p<0.01   *** p<0.001")
    A(SEP)

    A("")
    A("  TABLE 5 — BUCKET-LEVEL RANK CORRELATION  (G(c,k) vs BLEU_k per bucket)")
    A(SEP)
    A(f"  {'Bucket':<14}  {'GRAD G vs BLEU_k':>20}  {'GRAD G vs chrF_k':>20}")
    A(f"  {'':14}  {'Spearman ρ':>12}  {'p':>6}  {'Sig':>4}"
      f"  {'Spearman ρ':>12}  {'p':>6}  {'Sig':>4}")
    A(f"  {'-'*85}")
    for k in range(K):
        G_k    = [system_results[s][2][k] for s in sys_order]
        bleu_k = [bleu_bucket[s][k]       for s in sys_order]
        chrf_k = [chrf_bucket[s][k]       for s in sys_order]
        if sum(G_k) < EPS or sum(bleu_k) < EPS:
            A(f"  {BUCKET_LABELS[k]:<14}  {'N/A':>12}  {'':>6}  {'':>4}"
              f"  {'N/A':>12}  {'':>6}  {'':>4}")
            continue
        r1, p1 = spearman_rho(G_k, bleu_k)
        r2, p2 = spearman_rho(G_k, chrf_k)
        A(f"  {BUCKET_LABELS[k]:<14}  {r1:>12.4f}  {p1:>6.3f}  {sig_marker(p1):>4}"
          f"  {r2:>12.4f}  {p2:>6.3f}  {sig_marker(p2):>4}")
    A(SEP)

    A("")
    A("  TABLE 6 — PAIRWISE SIGNIFICANCE TESTS  (GRAD-v3, bootstrap + Wilcoxon)")
    A(SEP)
    A(f"  Bootstrap: {N_BOOT} resamples on sentence-level GRAD scores")
    A(f"  Wilcoxon:  signed-rank test on sentence-level GRAD differences")
    A(f"  H0: no difference in mean sentence-level GRAD between system A and B")
    A(SEP)
    A(f"  {'A vs B':<36}  {'Obs.Δ':>8}  "
      f"{'Boot p':>8}  {'Sig':>4}  {'W stat':>8}  {'Wilcox p':>9}  {'Sig':>4}")
    A(f"  {'-'*95}")

    sys_sent = {}
    for s in sys_order:
        flat = []
        for k, pairs in enumerate(system_buckets[s]):
            for _, h, r in pairs:
                ht = tokenize(h); rt = tokenize(r)
                p  = pfd(ht, rt)
                sl = min(1.0, ssc(ht, rt, k) * ssc_adapt_table[k])
                m  = msd(h, r)
                g  = harm(p, sl, m, 1.0, 1.0, 1.0)
                flat.append(g)
        sys_sent[s] = flat

    for i, sa in enumerate(sys_order):
        for sb in sys_order[i + 1:]:
            scores_a = sys_sent[sa]
            scores_b = sys_sent[sb]
            min_n = min(len(scores_a), len(scores_b))
            if min_n < 4:
                continue
            sa_ = scores_a[:min_n]
            sb_ = scores_b[:min_n]
            obs, bp, ci_lo, ci_hi = bootstrap_diff(sa_, sb_)
            W, wp = wilcoxon_sign_rank(sa_, sb_)
            label = f"{sa} vs {sb}"
            Wstr  = f"{W:.1f}" if W == W else "N/A"
            wpstr = f"{wp:.4f}" if wp == wp else " N/A"
            A(f"  {label:<36}  {obs:>+8.4f}  "
              f"{bp:>8.4f}  {sig_marker(bp):>4}  {Wstr:>8}  "
              f"{wpstr:>9}  {sig_marker(wp):>4}")
    A(SEP)
    A(f"  Significance: * p<0.05   ** p<0.01   *** p<0.001")
    A(SEP)

    A("")
    A("  TABLE 7 — BUCKET LENGTH SENSITIVITY SIGNIFICANCE")
    A("  Tests whether G(c,k) scores differ significantly between B1 and B5.")
    A("  Δ(B1-B5) < 0 → IMPROVING profile (G increases with length).")
    A("  Δ(B1-B5) > 0 → DEGRADING profile (G decreases with length).")
    A(f"  Bootstrap test: sentence-level GRAD at B1 vs B5 per system")
    A(SEP)
    A(f"  {'System':<18}  {'G_B1':>8}  {'G_B5':>8}  {'Δ(B1-B5)':>10}  {'LSI':>7}  "
      f"{'Boot p':>8}  {'Sig':>4}  {'W':>8}  {'Wilcox p':>9}  {'Sig':>4}")
    A(f"  {'-'*108}")
    for s in sys_order:
        bucket_lists = system_buckets[s]
        b1_scores = [harm(pfd(tokenize(h), tokenize(r)),
                          min(1.0, ssc(tokenize(h), tokenize(r), 0) * ssc_adapt_table[0]),
                          msd(h, r), 1.0, 1.0, 1.0)
                     for _, h, r in bucket_lists[0]] if bucket_lists[0] else []
        b5_scores = [harm(pfd(tokenize(h), tokenize(r)),
                          min(1.0, ssc(tokenize(h), tokenize(r), 4) * ssc_adapt_table[4]),
                          msd(h, r), 1.0, 1.0, 1.0)
                     for _, h, r in bucket_lists[4]] if bucket_lists[4] else []
        if len(b1_scores) < 4 or len(b5_scores) < 4:
            A(f"  {s:<18}  (insufficient data)")
            continue
        min_n = min(len(b1_scores), len(b5_scores))
        b1_ = b1_scores[:min_n]; b5_ = b5_scores[:min_n]
        g1 = system_results[s][2][0]
        g5 = system_results[s][2][4]
        lsi_s = system_results[s][3].get("lsi", 0.0)
        obs, bp, _, _ = bootstrap_diff(b1_, b5_)
        W, wp = wilcoxon_sign_rank(b1_, b5_)
        Wstr = f"{W:.1f}" if W == W else "N/A"
        wpstr = f"{wp:.4f}" if wp == wp else "  N/A"
        A(f"  {s:<18}  {g1:>8.4f}  {g5:>8.4f}  {g1-g5:>+10.4f}  {lsi_s:>+7.4f}  "
          f"{bp:>8.4f}  {sig_marker(bp):>4}  {Wstr:>8}  "
          f"{wpstr:>9}  {sig_marker(wp):>4}")
    A(SEP)

    A("")
    A("  TABLE 8 — SUMMARY STATISTICS  (GRAD-v3 distribution across systems)")
    A(SEP)
    gv = [grad_scores[s] for s in sys_order]
    bv = [bleu_total[s]  for s in sys_order]
    cv = [chrf_total[s]  for s in sys_order]
    A(f"  {'Metric':<12}  {'Mean':>8}  {'Std':>8}  {'Min':>8}  "
      f"{'Median':>8}  {'Max':>8}  {'IQR':>8}  {'CV%':>8}")
    A(f"  {'-'*80}")
    for label, vals in [("GRAD-v3", gv), ("BLEU", bv), ("chrF", cv)]:
        arr = np.array(vals)
        q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
        cv_pct = float(np.std(arr) / np.mean(arr) * 100) if np.mean(arr) > EPS else 0.0
        A(f"  {label:<12}  {float(np.mean(arr)):>8.4f}  {float(np.std(arr)):>8.4f}  "
          f"{float(np.min(arr)):>8.4f}  {float(np.median(arr)):>8.4f}  "
          f"{float(np.max(arr)):>8.4f}  {q75-q25:>8.4f}  {cv_pct:>7.1f}%")
    A(SEP)

    A("")
    A(SEP2)
    A("  NOTES")
    A(SEP2)
    A("""
  BLEU: sentence-smoothed (Chen & Cherry 2014 method, max_n=4).
  chrF: character n-gram F-score (β=2, max_n=6), consistent with WMT usage.
  Bootstrap: paired, 2000 resamples, two-tailed, H0 centred under null.
  Wilcoxon: signed-rank on paired sentence-level scores, normal approximation.
  Significance: * p<0.05  ** p<0.01  *** p<0.001  (no FDR correction applied).
  Sentence-level GRAD proxy uses uniform weights w1=w2=w3=1 for bootstrap
  (full corpus-level GRAD uses adaptive weights after stability check).
  PCS (Profile Consistency Score): bidirectional DSP — exp(−γ·|β_e|)×exp(−γ·|β_l|).
    Rewards flat profiles; penalises both DEGRADING and IMPROVING slopes equally.
    Replaces one-directional DSP (exp(γ·min(β,0))) for universal cross-LP evaluation.
  LSI (Length Sensitivity Index): (G_B5−G_B1)/max(|G_B5|,|G_B1|) ∈ [−1,+1].
    Diagnostic companion metric — not used in GRAD score, reported separately.
  SSC scale: LP-aware. Analytic targets (EN/FR/DE/HI): ×1.0 all buckets.
    Complex/agglutinative targets (Sanskrit etc.): ×1.5 at B3, ×2.5 at B4-B5.
""")
    A(SEP2)
    return "\n".join(lines)


def main():
    pa = argparse.ArgumentParser(
        description="Statistical analysis of GRAD-v3 results with BLEU/chrF proxy")
    pa.add_argument("--root",       "-r", default=None)
    pa.add_argument("--model-dirs", "-m", nargs="+", default=None)
    pa.add_argument("--lang-pair",  default="unknown")
    pa.add_argument("--split",      default="zeroshot")
    pa.add_argument("--out-dir",    "-o", default="./grad_results")
    args = pa.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.model_dirs:
        entries = [(args.lang_pair, args.split,
                    os.path.basename(d.rstrip("/\\")), d)
                   for d in args.model_dirs]
    elif args.root:
        entries = discover_models(args.root,
                                  args.lang_pair if args.lang_pair != "unknown" else None,
                                  args.split     if args.split     != "zeroshot" else None)
        if not entries:
            entries = discover_models(args.root,
                                      args.lang_pair if args.lang_pair != "unknown" else None)
    else:
        pa.error("Provide --root or --model-dirs")

    if not entries:
        sys.exit("ERROR: No model directories with *_B?.csv files found.")

    groups = defaultdict(list)
    for lp, sp, nm, md in entries:
        groups[(lp, sp)].append((nm, md))

    for (lp, sp), models in sorted(groups.items()):
        print(f"\n{'='*60}")
        print(f"  Stats  |  {lp}  |  {sp}  |  {len(models)} models")
        print(f"{'='*60}")

        system_buckets  = {}
        system_results  = {}
        bleu_total      = {}
        chrf_total      = {}
        bleu_bucket_all = {}
        chrf_bucket_all = {}

        ssc_tbl = get_ssc_adapt(lp)
        ssc_type = ("COMPLEX (×2.5 at B4-B5)" if ssc_tbl is SSC_ADAPT_COMPLEX
                    else "ANALYTIC (×1.0 all buckets)")
        print(f"  SSC scale: {ssc_type}")

        for nm, md in models:
            print(f"  Computing {nm} ...", end=" ", flush=True)
            bl = load_model_buckets(md, nm)
            system_buckets[nm] = bl

            grad, bd, gs, meta = compute_grad(bl, ssc_tbl)
            system_results[nm] = (grad, bd, gs, meta)

            all_pairs   = []
            bleu_bk     = []
            chrf_bk     = []
            for k in range(K):
                pairs = [(h, r) for _, h, r in bl[k]]
                bleu_bk.append(corpus_bleu(pairs))
                chrf_bk.append(corpus_chrf(pairs))
                all_pairs.extend(pairs)
            bleu_total[nm]      = corpus_bleu(all_pairs)
            chrf_total[nm]      = corpus_chrf(all_pairs)
            bleu_bucket_all[nm] = bleu_bk
            chrf_bucket_all[nm] = chrf_bk

            print(f"GRAD={grad:.4f}  BLEU={bleu_total[nm]:.4f}  "
                  f"chrF={chrf_total[nm]:.4f}")

        sys_order = sorted(system_results.keys(),
                           key=lambda s: system_results[s][0], reverse=True)

        report = build_full_report(
            lp, sp, sys_order,
            {s: system_results[s][0] for s in sys_order},
            bleu_total, chrf_total,
            bleu_bucket_all, chrf_bucket_all,
            system_results, system_buckets,
            ssc_adapt_table=ssc_tbl)

        out_path = os.path.join(args.out_dir, f"{lp}_{sp}_stats.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  Stats report saved → {out_path}")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
