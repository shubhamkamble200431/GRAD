import os, sys, math, glob, argparse, unicodedata, csv
from collections import defaultdict
import numpy as np

BUCKET_SHORT  = ["B1", "B2", "B3", "B4", "B5"]
BUCKET_LABELS = ["B1(1-5)", "B2(6-10)", "B3(11-15)", "B4(16-20)", "B5(21+)"]
K             = 5
POWER_P       = 2
GAMMA         = 4.0
EPS           = 1e-9
EPS_FLOOR     = 1e-3
MIN_STABLE    = 20

SSC_ADAPT_COMPLEX  = {0: 1.0, 1: 1.0, 2: 1.5, 3: 2.5, 4: 2.5}
SSC_ADAPT_ANALYTIC = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
SSC_ADAPT = SSC_ADAPT_COMPLEX
COMPLEX_TARGET_PAIRS = {"san-hin", "san_hin", "sa-hi", "sa_hi"}

def get_ssc_adapt(lang_pair):
    lp = str(lang_pair).lower().replace("/", "-")
    return SSC_ADAPT_COMPLEX if lp in COMPLEX_TARGET_PAIRS else SSC_ADAPT_ANALYTIC

VARIANT_NAMES = [
    "GRAD-v1",
    "Fix-1: Adapt.SSC",
    "Fix-2: Rel.Slope",
    "Fix-3: CbrtScale",
    "Fix-1+2",
    "GRAD-v3 (1+2+3)",
    "Fix-4: LP-Scale",
    "GRAD-univ (1-5)",
]


def tokenize(t):
    return [x for x in t.strip().split() if x]

def char_list(t):
    return list(unicodedata.normalize("NFC", t.strip()))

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

def ssc_raw(hyp, ref, bidx):
    n   = 3
    L   = len(ref)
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

def ssc_adapt(hyp, ref, bidx):
    n   = {0: 3, 1: 3, 2: 2, 3: 1, 4: 1}[bidx]
    L   = len(ref)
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
    if len(pl) < MIN_STABLE:
        return 1.0, 1.0, 1.0
    def sd(v):
        return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    sds = [sd(pl), sd(sl), sd(ml)]
    tot = sum(sds)
    if tot < EPS: return 1.0, 1.0, 1.0
    return 3 * sds[0] / tot, 3 * sds[1] / tot, 3 * sds[2] / tot

def harm(p, s, m, w1, w2, w3):
    d = w1 / (p + EPS) + w2 / (s + EPS) + w3 / (m + EPS)
    return float(min(1.0, max(0.0, 3.0 / d)))

def power_mean(vals):
    v = np.array(vals, dtype=float)
    return float((np.mean(v ** POWER_P)) ** (1.0 / POWER_P))

def deg_class(be, bl):
    if   be <  -0.05 and bl <  -0.02: return "MONOTONE"
    elif be <  -0.05:                  return "EARLY"
    elif bl <  -0.02:                  return "LATE"
    elif be >   0.05 or  bl >  0.02:  return "IMPROVING"
    else:                              return "FLAT"


def dsp_absolute(G):
    be = float(np.polyfit([1, 2, 3], G[:3], 1)[0])
    bl = float(np.polyfit([3, 4, 5], G[2:], 1)[0])
    d  = math.exp(GAMMA * min(be, 0)) * math.exp(GAMMA * min(bl, 0))
    return d, be, bl

def dsp_relative(G):
    be_raw = float(np.polyfit([1, 2, 3], G[:3], 1)[0])
    bl_raw = float(np.polyfit([3, 4, 5], G[2:], 1)[0])
    be     = float(np.clip(be_raw / (float(np.mean(G[:3])) + EPS), -1, 1))
    bl     = float(np.clip(bl_raw / (float(np.mean(G[2:])) + EPS), -1, 1))
    d      = math.exp(GAMMA * min(be, 0)) * math.exp(GAMMA * min(bl, 0))
    return d, be, bl

def dsp_pcs(G):
    be_raw = float(np.polyfit([1, 2, 3], G[:3], 1)[0])
    bl_raw = float(np.polyfit([3, 4, 5], G[2:], 1)[0])
    be     = float(np.clip(be_raw / (float(np.mean(G[:3])) + EPS), -1, 1))
    bl     = float(np.clip(bl_raw / (float(np.mean(G[2:])) + EPS), -1, 1))
    pcs    = math.exp(-GAMMA * abs(be)) * math.exp(-GAMMA * abs(bl))
    return pcs, be, bl


def extract_bucket_components(bucket_lists, use_adapt_ssc=False):
    bd = []
    gs = []
    for k, pairs in enumerate(bucket_lists):
        if not pairs:
            bd.append({"n": 0, "pfd": 0.0, "ssc": 0.0, "msd": 0.0,
                       "w1": 1.0, "w2": 1.0, "w3": 1.0, "G": 0.0})
            gs.append(0.0)
            continue

        pl = [pfd(tokenize(h), tokenize(r)) for _, h, r in pairs]
        if use_adapt_ssc:
            sl_ = [ssc_adapt(tokenize(h), tokenize(r), k) for _, h, r in pairs]
        else:
            sl_ = [ssc_raw(tokenize(h), tokenize(r), k)   for _, h, r in pairs]
        ml  = [msd(h, r) for _, h, r in pairs]

        w1, w2, w3 = adaptive_weights(pl, sl_, ml)
        pv = float(np.mean(pl))
        sv = float(np.mean(sl_))
        mv = float(np.mean(ml))
        g  = harm(pv, sv, mv, w1, w2, w3)

        bd.append({"n": len(pairs), "pfd": round(pv, 4), "ssc": round(sv, 4),
                   "msd": round(mv, 4), "w1": round(w1, 4),
                   "w2": round(w2, 4), "w3": round(w3, 4), "G": round(g, 6)})
        gs.append(g)
    return gs, bd


def assemble(G, dsp_fn, scale_fn=None):
    active = [g for g in G if g > 0]
    if not active:
        return 0.0, {"G": G, "pm": 0.0, "dsp": 0.0, "floor": 0.0,
                     "be": 0.0, "bl": 0.0}
    pm        = power_mean(active)
    dsp_, be, bl = dsp_fn(G)
    floor     = max(float(min(active)), EPS_FLOOR)
    raw       = pm * dsp_ * floor
    score     = scale_fn(raw) if scale_fn else raw
    return score, {"G": G, "pm": pm, "dsp": dsp_, "floor": floor,
                   "be": be, "bl": bl}


def grad_v1(bl):
    G, _ = extract_bucket_components(bl, use_adapt_ssc=False)
    return assemble(G, dsp_absolute)

def grad_fix1(bl):
    G, _ = extract_bucket_components(bl, use_adapt_ssc=True)
    return assemble(G, dsp_absolute)

def grad_fix2(bl):
    G, _ = extract_bucket_components(bl, use_adapt_ssc=False)
    return assemble(G, dsp_relative)

def grad_fix3(bl):
    G, _ = extract_bucket_components(bl, use_adapt_ssc=False)
    return assemble(G, dsp_absolute, lambda x: x ** (1 / 3))

def grad_fix12(bl):
    G, _ = extract_bucket_components(bl, use_adapt_ssc=True)
    return assemble(G, dsp_relative)

def grad_v3(bl):
    G, _ = extract_bucket_components(bl, use_adapt_ssc=True)
    return assemble(G, dsp_relative, lambda x: x ** (1 / 3))

VARIANT_FNS = [grad_v1, grad_fix1, grad_fix2, grad_fix3, grad_fix12, grad_v3]


def build_variant_configs(lp_ssc_adapt):
    _no   = {k: 1.0 for k in range(K)}
    _cplx = SSC_ADAPT_COMPLEX
    _lp   = lp_ssc_adapt
    return [
        ("GRAD-v1",          False, _no,   dsp_absolute, None),
        ("Fix-1: Adapt.SSC", True,  _cplx, dsp_absolute, None),
        ("Fix-2: Rel.Slope", False, _no,   dsp_relative, None),
        ("Fix-3: CbrtScale", False, _no,   dsp_absolute, lambda x: x ** (1 / 3)),
        ("Fix-1+2",          True,  _cplx, dsp_relative, None),
        ("GRAD-v3 (1+2+3)",  True,  _cplx, dsp_relative, lambda x: x ** (1 / 3)),
        ("Fix-4: LP-Scale",  True,  _lp,   dsp_relative, lambda x: x ** (1 / 3)),
        ("GRAD-univ (1-5)",  True,  _lp,   dsp_pcs,      lambda x: x ** (1 / 3)),
    ]


def rank_dict(scores):
    return {s: i + 1 for i, s in enumerate(
        sorted(scores, key=scores.get, reverse=True))}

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
    return (conc - disc) / total if total > 0 else 0.0

def spearman_rho(x, y):
    n = len(x)
    if n < 2: return 0.0
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    d2 = float(np.sum((rx - ry) ** 2))
    return 1.0 - 6.0 * d2 / (n * (n ** 2 - 1))


def precompute_components(system_buckets):
    precomp = {}
    for model, bucket_lists in system_buckets.items():
        precomp[model] = {}
        for k, pairs in enumerate(bucket_lists):
            if not pairs:
                precomp[model][k] = {
                    "pfd": np.array([]), "ssc_raw": np.array([]),
                    "ssc_adapt": np.array([]), "msd": np.array([]),
                }
                continue
            pfd_v   = np.array([pfd(tokenize(h), tokenize(r))       for _, h, r in pairs])
            raw_v   = np.array([ssc_raw(tokenize(h), tokenize(r), k) for _, h, r in pairs])
            adpt_v  = np.array([ssc_adapt(tokenize(h), tokenize(r), k) for _, h, r in pairs])
            msd_v   = np.array([msd(h, r)                            for _, h, r in pairs])
            precomp[model][k] = {
                "pfd": pfd_v, "ssc_raw": raw_v,
                "ssc_adapt": adpt_v, "msd": msd_v,
            }
    return precomp


def _grad_from_arrays(precomp_model, use_adapt_ssc, ssc_adapt_table, dsp_fn, scale_fn):
    if ssc_adapt_table is None:
        ssc_adapt_table = {k: 1.0 for k in range(K)}
    gs = []
    for k in range(K):
        arr = precomp_model[k]
        n   = len(arr["pfd"])
        if n == 0:
            gs.append(0.0)
            continue
        ssc_key = "ssc_adapt" if use_adapt_ssc else "ssc_raw"
        w1, w2, w3 = adaptive_weights(
            arr["pfd"].tolist(), arr[ssc_key].tolist(), arr["msd"].tolist()
        )
        pv = float(arr["pfd"].mean())
        sv = float(arr[ssc_key].mean())
        if use_adapt_ssc:
            sv = min(1.0, sv * ssc_adapt_table[k])
        mv = float(arr["msd"].mean())
        gs.append(harm(pv, sv, mv, w1, w2, w3))

    active = [g for g in gs if g > 0]
    if not active:
        return 0.0, {"G": gs, "pm": 0.0, "dsp": 0.0, "floor": 0.0, "be": 0.0, "bl": 0.0}
    pm        = power_mean(active)
    dsp_, be, bl = dsp_fn(gs)
    floor     = max(float(min(active)), EPS_FLOOR)
    raw       = pm * dsp_ * floor
    score     = scale_fn(raw) if scale_fn else raw
    return score, {"G": gs, "pm": pm, "dsp": dsp_, "floor": floor, "be": be, "bl": bl}


def bootstrap_top_gap_fast(precomp, variant_name, use_adapt_ssc, ssc_adapt_table,
                            dsp_fn, scale_fn, n_boot=2000, ci=0.95):
    if ssc_adapt_table is None:
        ssc_adapt_table = {k: 1.0 for k in range(K)}
    sys_list = list(precomp.keys())
    rng  = np.random.default_rng(42)
    gaps = []
    ssc_key = "ssc_adapt" if use_adapt_ssc else "ssc_raw"

    for _ in range(n_boot):
        sc_boot = {}
        for s in sys_list:
            arr_s = precomp[s]
            gs = []
            for k in range(K):
                arr = arr_s[k]
                n   = len(arr["pfd"])
                if n == 0:
                    gs.append(0.0)
                    continue
                idx = rng.integers(0, n, size=n)
                pv  = float(arr["pfd"][idx].mean())
                sv  = float(arr[ssc_key][idx].mean())
                if use_adapt_ssc:
                    sv = min(1.0, sv * ssc_adapt_table[k])
                mv  = float(arr["msd"][idx].mean())
                gs.append(harm(pv, sv, mv, 1.0, 1.0, 1.0))
            active = [g for g in gs if g > 0]
            if not active:
                sc_boot[s] = 0.0
                continue
            pm        = power_mean(active)
            dsp_, _, _ = dsp_fn(gs)
            floor     = max(float(min(active)), EPS_FLOOR)
            raw       = pm * dsp_ * floor
            sc_boot[s] = scale_fn(raw) if scale_fn else raw

        sc_vals = sorted(sc_boot.values(), reverse=True)
        if len(sc_vals) >= 2:
            gaps.append(sc_vals[0] - sc_vals[1])

    if not gaps:
        return 0.0, 0.0, 0.0
    alpha = (1 - ci) / 2
    lo = float(np.percentile(gaps, alpha * 100))
    hi = float(np.percentile(gaps, (1 - alpha) * 100))
    return float(np.mean(gaps)), lo, hi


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
            try:
                sl = int(parts[col_slen])
            except ValueError:
                continue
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

def format_ablation_report(lang_pair, split, system_buckets, scores, metas,
                            variant_configs=None, precomp=None):
    sys_order = sorted(system_buckets.keys(),
                       key=lambda s: scores["GRAD-v1"][s], reverse=True)
    n_sys = len(sys_order)
    n_var = len(VARIANT_NAMES)
    lines = []
    A = lines.append

    A(SEP2)
    A(f"  GRAD ABLATION STUDY  |  Lang-pair: {lang_pair.upper()}  |"
      f"  Split: {split}  |  Systems: {n_sys}  |  Variants: {n_var}")
    A(SEP2)

    A("")
    A("  TABLE 1 — GRAD SCORES PER VARIANT")
    A(SEP)
    vn_head = "".join(f"  {v[:20]:>22}" for v in VARIANT_NAMES)
    A(f"  {'System':<18}{vn_head}")
    A(f"  {'-'*130}")
    for sys in sys_order:
        row = f"  {sys:<18}"
        for vn in VARIANT_NAMES:
            row += f"  {scores[vn][sys]:>22.6f}"
        A(row)
    A(SEP)

    A("")
    A("  TABLE 2 — RANKINGS PER VARIANT  (Δ = change vs GRAD-v1 baseline)")
    A(SEP)
    base_ranks = rank_dict(scores["GRAD-v1"])
    rk_head = "".join(f"  {'Rank':>5}{'Δ':>4}" for _ in VARIANT_NAMES)
    A(f"  {'System':<18}{rk_head}")
    A(f"  {'Variant →':<18}"
      + "".join(f"  {v[:9]:>9}" for v in VARIANT_NAMES))
    A(f"  {'-'*130}")
    for sys in sys_order:
        row = f"  {sys:<18}"
        for vn in VARIANT_NAMES:
            rk = rank_dict(scores[vn])[sys]
            dr = rk - base_ranks[sys]
            arr = f"({dr:+d})" if dr != 0 else "(=)"
            row += f"  {rk:>5}{arr:>4}"
        A(row)
    A(SEP)

    A("")
    A("  TABLE 3 — RANK STABILITY  (Kendall τ between variant pairs)")
    A(SEP)
    all_ranks = {vn: rank_dict(scores[vn]) for vn in VARIANT_NAMES}
    A(f"  {'':22}" + "".join(f"  {v[:12]:>14}" for v in VARIANT_NAMES))
    A(f"  {'-'*128}")
    for v1 in VARIANT_NAMES:
        row = f"  {v1[:20]:<22}"
        for v2 in VARIANT_NAMES:
            tau = kendall_tau(all_ranks[v1], all_ranks[v2])
            row += f"  {tau:>14.4f}"
        A(row)
    A(SEP)

    A("")
    A("  TABLE 4 — VARIANT DIAGNOSTICS")
    A(SEP)
    A(f"  {'Variant':<24}  {'ρ(DSP,GRAD)':>13}  {'ρ(Floor,GRAD)':>14}  "
      f"{'ρ(PM,GRAD)':>11}  {'DynRange':>10}  {'TopGap':>9}  "
      f"{'TopGap%':>8}  {'MidSpread':>10}")
    A(f"  {'-'*115}")
    for vn in VARIANT_NAMES:
        sc_vals   = [scores[vn][s] for s in sys_order]
        dsp_vals  = [metas[vn][s]["dsp"]   for s in sys_order]
        fl_vals   = [metas[vn][s]["floor"] for s in sys_order]
        pm_vals   = [metas[vn][s]["pm"]    for s in sys_order]
        sorted_sc = sorted(sc_vals, reverse=True)
        rho_dsp   = spearman_rho(dsp_vals,  sc_vals)
        rho_fl    = spearman_rho(fl_vals,   sc_vals)
        rho_pm    = spearman_rho(pm_vals,   sc_vals)
        dyn       = max(sc_vals) - min(sc_vals)
        top_g     = sorted_sc[0] - sorted_sc[1] if len(sorted_sc) > 1 else 0.0
        top_pct   = top_g / sorted_sc[0] * 100 if sorted_sc[0] > 0 else 0.0
        mid_sp    = (max(sorted_sc[2:5]) - min(sorted_sc[2:5])
                     if len(sorted_sc) >= 5 else 0.0)
        A(f"  {vn:<24}  {rho_dsp:>13.4f}  {rho_fl:>14.4f}  "
          f"{rho_pm:>11.4f}  {dyn:>10.6f}  {top_g:>9.6f}  "
          f"{top_pct:>7.1f}%  {mid_sp:>10.6f}")
    A(SEP)

    A("")
    A("  TABLE 5 — DSP & SLOPE COMPONENTS PER VARIANT")
    A(SEP)
    for vn in VARIANT_NAMES:
        A(f"\n  Variant: {vn}")
        A(f"  {'System':<18}  {'Score':>9}  {'PM':>7}  {'DSP':>8}  "
          f"{'Floor':>7}  {'β_early':>9}  {'β_late':>8}  Profile")
        A(f"  {'-'*90}")
        vn_ranks = sorted(sys_order, key=lambda s: scores[vn][s], reverse=True)
        for sys in vn_ranks:
            m  = metas[vn][sys]
            be = m["be"]
            bl = m["bl"]
            A(f"  {sys:<18}  {scores[vn][sys]:>9.6f}  {m['pm']:>7.4f}  "
              f"{m['dsp']:>8.4f}  {m['floor']:>7.4f}  "
              f"{be:>9.4f}  {bl:>8.4f}  {deg_class(be, bl)}")
    A(SEP)

    A("")
    A("  TABLE 6 — PER-BUCKET G(c,k) COMPARISON: GRAD-v1 vs GRAD-v3")
    A(SEP)
    bl_head = "  ".join(f"{b:>9}" for b in BUCKET_SHORT)
    for vn in ["GRAD-v1", "GRAD-v3 (1+2+3)"]:
        A(f"\n  Variant: {vn}")
        A(f"  {'System':<18}  {bl_head}  {'GRAD':>10}")
        A(f"  {'-'*80}")
        vn_ranks = sorted(sys_order, key=lambda s: scores[vn][s], reverse=True)
        for sys in vn_ranks:
            G_vals = metas[vn][sys]["G"]
            gs_str = "  ".join(f"{v:>9.4f}" for v in G_vals)
            A(f"  {sys:<18}  {gs_str}  {scores[vn][sys]:>10.6f}")
    A(SEP)

    A("")
    A("  TABLE 7 — SSC RAW (n=3) vs ADAPTIVE  (bucket mean across all pairs)")
    A(SEP)
    raw_ssc_data  = {}
    adpt_ssc_data = {}
    if precomp is not None:
        for sys in system_buckets:
            raw_ssc_data[sys]  = [
                float(precomp[sys][k]["ssc_raw"].mean())  if len(precomp[sys][k]["ssc_raw"])  > 0 else 0.0
                for k in range(K)]
            adpt_ssc_data[sys] = [
                float(precomp[sys][k]["ssc_adapt"].mean()) if len(precomp[sys][k]["ssc_adapt"]) > 0 else 0.0
                for k in range(K)]
    else:
        for sys, bl in system_buckets.items():
            _, bd_raw  = extract_bucket_components(bl, use_adapt_ssc=False)
            _, bd_adpt = extract_bucket_components(bl, use_adapt_ssc=True)
            raw_ssc_data[sys]  = [bd_raw[k]["ssc"]  for k in range(K)]
            adpt_ssc_data[sys] = [bd_adpt[k]["ssc"] for k in range(K)]

    A(f"  {'System':<18}  "
      + "  ".join(f"{'B'+str(k+1)+'_raw':>9}" for k in range(K))
      + "  "
      + "  ".join(f"{'B'+str(k+1)+'_adpt':>9}" for k in range(K)))
    A(f"  {'-'*105}")
    for sys in sys_order:
        raw_s  = "  ".join(f"{v:>9.4f}" for v in raw_ssc_data[sys])
        adpt_s = "  ".join(f"{v:>9.4f}" for v in adpt_ssc_data[sys])
        A(f"  {sys:<18}  {raw_s}  {adpt_s}")
    A(SEP)

    A("")
    A("  TABLE 8 — BOOTSTRAP 95% CI ON TOP-GAP  (2000 sentence resamples)")
    A("  Method: resample sentences within each bucket, recompute GRAD from means.")
    A(SEP)
    A(f"  {'Variant':<26}  {'Mean Gap':>10}  {'CI Lower':>10}  "
      f"{'CI Upper':>10}  {'Significant?':>14}")
    A(f"  {'-'*78}")
    if precomp is not None and variant_configs is not None:
        for vname, use_adapt, ssc_tbl, dsp_fn, scale_fn in variant_configs:
            mean_g, lo, hi = bootstrap_top_gap_fast(
                precomp, vname, use_adapt, ssc_tbl, dsp_fn, scale_fn, n_boot=2000)
            sig = "YES" if lo > 0 else "NO"
            A(f"  {vname:<26}  {mean_g:>10.6f}  {lo:>10.6f}  {hi:>10.6f}  {sig:>14}")
    elif precomp is not None:
        for vn, fn in zip(VARIANT_NAMES[:6], VARIANT_FNS):
            mean_g, lo, hi = bootstrap_top_gap_fast(
                precomp, vn, False, {k: 1.0 for k in range(K)}, dsp_absolute, None)
            sig = "YES" if lo > 0 else "NO"
            A(f"  {vn:<26}  {mean_g:>10.6f}  {lo:>10.6f}  {hi:>10.6f}  {sig:>14}")
    else:
        A(f"  (precomputed arrays unavailable — bootstrap skipped)")
    A(SEP)

    A("")
    A(SEP2)
    A("  ISSUE RESOLUTION SUMMARY")
    A(SEP2)

    v1_sc   = scores["GRAD-v1"]
    v1_dsps = {s: metas["GRAD-v1"][s]["dsp"] for s in sys_order}
    v3_sc   = scores["GRAD-v3 (1+2+3)"]
    v3_dsps = {s: metas["GRAD-v3 (1+2+3)"][s]["dsp"] for s in sys_order}
    dsp_rho_v1 = spearman_rho([v1_dsps[s] for s in sys_order],
                              [v1_sc[s]   for s in sys_order])
    dsp_rho_v3 = spearman_rho([v3_dsps[s] for s in sys_order],
                              [v3_sc[s]   for s in sys_order])

    v1_top_gap = (sorted(v1_sc.values(), reverse=True)[0]
                  - sorted(v1_sc.values(), reverse=True)[1])
    v3_top_gap = (sorted(v3_sc.values(), reverse=True)[0]
                  - sorted(v3_sc.values(), reverse=True)[1])
    v1_pct = v1_top_gap / sorted(v1_sc.values(), reverse=True)[0] * 100
    v3_pct = v3_top_gap / sorted(v3_sc.values(), reverse=True)[0] * 100

    deg_cells = 0; total_b345 = 0
    for sys in sys_order:
        for k in [2, 3, 4]:
            has_data = (len(precomp[sys][k]["pfd"]) > 0
                        if precomp is not None else bool(system_buckets[sys][k]))
            if has_data:
                total_b345 += 1
                if raw_ssc_data.get(sys, [0]*K)[k] < 0.05:
                    deg_cells += 1
    pct_degen = deg_cells / total_b345 * 100 if total_b345 > 0 else 0.0

    vu_sc = scores.get("GRAD-univ (1-5)", {})
    vu_top_gap = 0.0; vu_pct = 0.0
    if vu_sc:
        vu_sorted = sorted(vu_sc.values(), reverse=True)
        if len(vu_sorted) >= 2:
            vu_top_gap = vu_sorted[0] - vu_sorted[1]
            vu_pct = vu_top_gap / vu_sorted[0] * 100 if vu_sorted[0] > 0 else 0.0

    v4_sc = scores.get("Fix-4: LP-Scale", {})
    dsp_rho_vu = 0.0
    if vu_sc:
        vu_dsps = {s: metas["GRAD-univ (1-5)"][s]["dsp"] for s in sys_order}
        dsp_rho_vu = spearman_rho([vu_dsps[s] for s in sys_order],
                                  [vu_sc[s]   for s in sys_order])

    A(f"""
  ISSUE 1 — SSC 3-gram harshness at B3-B5
  {'-'*70}
  Degenerate SSC cells (< 0.05) at B3-B5: {deg_cells}/{total_b345} ({pct_degen:.1f}%)
  Fix-1 applies adaptive n-gram order: n=3 at B1-B2, n=2 at B3, n=1 at B4-B5.
  Scale factors (GRAD-v3): B3×1.5, B4-B5×2.5 (designed for morphologically complex targets).
  Effect: harmonic mean no longer collapses on near-zero SSC at long buckets.
  Rank changes from GRAD-v1→Fix-1: see Table 2.

  ISSUE 2 — DSP correlation sign
  {'-'*70}
  ρ(DSP, GRAD) under GRAD-v1  : {dsp_rho_v1:+.4f}
  ρ(DSP, GRAD) under GRAD-v3  : {dsp_rho_v3:+.4f}
  Fix-2 normalises slope by bucket mean → relative degradation rate.
  Better systems no longer penalised for having a higher absolute G-score at B1.

  ISSUE 3 — Top-gap discriminability
  {'-'*70}
  GRAD-v1 top-gap  : {v1_top_gap:.6f}  ({v1_pct:.2f}% of top score)
  GRAD-v3 top-gap  : {v3_top_gap:.6f}  ({v3_pct:.2f}% of top score)
  GRAD-univ top-gap: {vu_top_gap:.6f}  ({vu_pct:.2f}% of top score)
  Fix-3 (cube root) is monotone — preserves all rankings exactly.
  See Table 8 for bootstrap CI: gap is significant only when CI lower > 0.

  ISSUE 4 — SSC scale factor universality (language-pair independence)
  {'-'*70}
  GRAD-v3 uses ×2.5 scale at B4-B5, designed for Sanskrit/agglutinative targets.
  For analytic/fusional targets (EN, FR, DE, HI with European training), ×2.5
  inflates B4-B5 SSC artificially, forcing positive G-score slopes → DSP=1.0.
  Fix-4 (LP-Scale) replaces the fixed ×2.5 with an LP-aware table:
    • Complex morphology (san-hin, etc.): B3×1.5, B4-B5×2.5  (original)
    • Analytic/fusional (en-hi, en-fr, fr-de, etc.): all buckets ×1.0
  Effect: G-score profiles no longer artificially forced upward at B4-B5.
  Rank changes from GRAD-v3→Fix-4: see Table 2.

  ISSUE 5 — DSP blind to IMPROVING profiles (one-directional penalty)
  {'-'*70}
  GRAD-v1/v2/v3 use: DSP = exp(γ·min(β,0)) — penalises only negative slopes.
  For zero-shot / low-resource settings, G-scores INCREASE with sentence length
  (short sentences are harder, domain mismatch worse at B1-B2).
  This gives DSP=1.000 for ALL systems → GRAD reduces to (PM × Floor)^(1/3).
  Fix-5 replaces with Profile Consistency Score (PCS), bidirectional:
    PCS = exp(−γ·|β_early|) × exp(−γ·|β_late|)
  PCS rewards FLAT profiles (consistent quality) and penalises both degrading
  (negative slope, deployment risk) and improving (positive slope, short-sentence
  weakness / zero-shot domain effect) profiles proportionally to slope magnitude.
  ρ(DSP, GRAD) under GRAD-univ: {dsp_rho_vu:+.4f}

  RECOMMENDED: GRAD-univ (Fix-1+2+3+4+5)
  Universal across language pairs and training regimes.
  For morphologically complex targets: identical to GRAD-v3 (LP-scale = complex).
  For analytic targets: correctly removes artificial B4-B5 amplification and
  provides discriminative PCS scores for all profile shapes (FLAT/DEGRADING/IMPROVING).
""")
    A(SEP2)
    return "\n".join(lines)


def main():
    pa = argparse.ArgumentParser(
        description="GRAD ablation study — 6 variants, no plots")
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
        print(f"  Ablation  |  {lp}  |  {sp}  |  {len(models)} models")
        print(f"{'='*60}")

        system_buckets = {}
        for nm, md in models:
            print(f"  Loading {nm} ...", end=" ", flush=True)
            bl = load_model_buckets(md, nm)
            system_buckets[nm] = bl
            print("ok")

        lp_ssc = get_ssc_adapt(lp)
        ssc_type = "COMPLEX (×2.5)" if lp_ssc is SSC_ADAPT_COMPLEX else "ANALYTIC (×1.0)"
        print(f"  SSC scale: {ssc_type}  →  Fix-4/GRAD-univ use LP-aware table")
        variant_configs = build_variant_configs(lp_ssc)

        print("  Precomputing sentence-level components ...", end=" ", flush=True)
        precomp = precompute_components(system_buckets)
        print("done")

        scores = {vn: {} for vn in VARIANT_NAMES}
        metas  = {vn: {} for vn in VARIANT_NAMES}
        for nm in system_buckets:
            for vname, use_adapt, ssc_tbl, dsp_fn, scale_fn in variant_configs:
                sc, meta = _grad_from_arrays(precomp[nm], use_adapt, ssc_tbl, dsp_fn, scale_fn)
                scores[vname][nm] = round(sc, 6)
                metas[vname][nm]  = meta

        report = format_ablation_report(lp, sp, system_buckets, scores, metas,
                                        variant_configs=variant_configs, precomp=precomp)

        out_path = os.path.join(args.out_dir, f"{lp}_{sp}_ablation.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  Ablation report saved → {out_path}")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
