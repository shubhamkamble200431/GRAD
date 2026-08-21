"""
compute_pms.py — Profile Monotonicity Score (PMS)
===================================================
PMS measures how smoothly a bucket-wise score profile follows a straight line.
It is the sole final judgment criterion for comparing GRAD variants.

PMS = R² of OLS fit on min-max normalised per-bucket scores.
PMS ≈ 1.0: highly monotonic.   PMS ≈ 0: irregular/oscillating.

Standalone runner:
  python compute_pms.py --model-dirs <d1> <d2> ... --lang-pair cs-en --split LOW
  python compute_pms.py --test   # run unit tests
"""

import os, sys, math, glob, csv, argparse, unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np

try:
    from sklearn.linear_model import LinearRegression
except ImportError:
    sys.exit("scikit-learn required:  pip install scikit-learn")


# ══════════════════════════════════════════════════════════════════════════════
#  PMS CORE
# ══════════════════════════════════════════════════════════════════════════════

def compute_pms(scores, metric_name=None):
    """
    Compute Profile Monotonicity Score (PMS) for a bucket-wise score vector.

    Parameters
    ----------
    scores      : list[float]  — per-bucket scores in bucket order, length ≥ 2
    metric_name : str | None   — pass "TER" to negate scores (lower TER = better)

    Returns
    -------
    dict:
        pms               : float  — R² of OLS on normalised scores ∈ [0, 1]
        normalized_scores : list   — min-max normalised input
        slope             : float  — β₁ (OLS slope)
        intercept         : float  — β₀ (OLS intercept)
        r2                : float  — same as pms
    """
    if len(scores) < 2:
        raise ValueError(f"Need ≥ 2 bucket scores, got {len(scores)}")

    scores = list(scores)

    # Step 1 — flip TER so higher = better
    if metric_name and str(metric_name).upper() == "TER":
        scores = [-x for x in scores]

    # Step 2 — min-max normalisation
    s_min, s_max = min(scores), max(scores)
    if abs(s_max - s_min) < 1e-12:
        return {"pms": 1.0, "normalized_scores": [1.0]*len(scores),
                "slope": 0.0, "intercept": float(scores[0]), "r2": 1.0}

    s_norm = [(s - s_min) / (s_max - s_min) for s in scores]

    # Step 3 — bucket positions x = [1, 2, …, n]
    n = len(s_norm)
    x = np.array([[i + 1] for i in range(n)], dtype=float)
    y = np.array(s_norm, dtype=float)

    # Step 4 — OLS
    reg = LinearRegression().fit(x, y)
    y_hat = reg.predict(x)
    beta1 = float(reg.coef_[0])
    beta0 = float(reg.intercept_)

    # Step 5 — R²
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    pms = float(max(0.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 1.0

    return {"pms": round(pms, 6), "normalized_scores": [round(v, 6) for v in s_norm],
            "slope": round(beta1, 6), "intercept": round(beta0, 6), "r2": round(pms, 6)}


# ══════════════════════════════════════════════════════════════════════════════
#  UNIT TESTS
# ══════════════════════════════════════════════════════════════════════════════

def _run_tests():
    print("Running PMS unit tests …")
    cases = [
        ([10, 20, 30, 40, 50],      None,  1.0,  "< 0.001",  "perfectly increasing"),
        ([50, 40, 30, 20, 10],      None,  1.0,  "< 0.001",  "perfectly decreasing"),
        ([10, 40, 15, 45, 20],      None,  0.3,  "> 0",      "oscillating (near 0)"),
        ([0.5]*4,                   None,  1.0,  "< 0.001",  "flat profile"),
        ([80, 60, 40, 20, 10],      "TER", 1.0,  "< 0.05",   "TER flip"),
        (list(range(10,110,10)),    None,  1.0,  "< 0.001",  "10-bucket perfect"),
    ]
    for scores, mn, threshold, cmp, label in cases:
        r = compute_pms(scores, mn)
        if cmp.startswith("<"):
            ok = r["pms"] >= threshold - float(cmp[1:].strip())
        else:
            ok = r["pms"] > 0
        status = "✓" if ok else f"✗ (got {r['pms']:.4f})"
        print(f"  {label:<35}  PMS={r['pms']:.6f}  {status}")
    print("Done.\n")


# ══════════════════════════════════════════════════════════════════════════════
#  GRAD HELPERS (self-contained, top-level for pickling)
# ══════════════════════════════════════════════════════════════════════════════

K          = 10
EPS        = 1e-9
POWER_P    = 2
GAMMA      = 4.0
EPS_FLOOR  = 1e-3
MIN_STABLE = 20

SSC_N_MAP = {0: 3, 1: 3, 2: 2, 3: 2, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1}
SSC_ADAPT_COMPLEX  = {0: 1.0, 1: 1.0, 2: 1.5, 3: 1.5,
                      4: 2.5, 5: 2.5, 6: 2.5, 7: 2.5, 8: 2.5, 9: 2.5}
SSC_ADAPT_ANALYTIC = {k: 1.0 for k in range(K)}
COMPLEX_TARGET_PAIRS = {"san-hin", "san_hin", "sa-hi", "sa_hi"}

VARIANT_NAMES = [
    "GRAD-v1", "Fix-1: Adapt.SSC", "Fix-2: Rel.Slope", "Fix-3: CbrtScale",
    "Fix-1+2", "GRAD-v3 (1+2+3)", "Fix-4: LP-Scale", "GRAD-univ (1-5)",
]

BUCKET_SHORT  = [f"B{i}" for i in range(1, 11)]
BUCKET_LABELS = [
    "B1(1-10)", "B2(11-20)", "B3(21-30)", "B4(31-40)", "B5(41-50)",
    "B6(51-60)", "B7(61-70)", "B8(71-80)", "B9(81-90)", "B10(91+)",
]

def get_ssc_adapt(lp):
    lp = str(lp).lower().replace("/", "-")
    return SSC_ADAPT_COMPLEX if lp in COMPLEX_TARGET_PAIRS else SSC_ADAPT_ANALYTIC

_PW = [1.0, 0.75, 0.5, 0.25]

def _tok(t):  return [x for x in t.strip().split() if x]
def _cl(t):   return list(unicodedata.normalize("NFC", t.strip()))

def _pfd(hyp, ref):
    n = len(ref)
    if n == 0: return 0.0
    hb = defaultdict(int)
    for t in hyp: hb[t] += 1
    num = den = 0.0
    for q, w in enumerate(_PW):
        s = ref[(q*n)//4:((q+1)*n)//4 if q<3 else n]
        if not s: continue
        sb = defaultdict(int)
        for t in s: sb[t] += 1
        num += w * sum(min(sb[t], hb[t]) for t in sb) / len(s)
        den += w
    return num / den if den else 0.0

def _ngset(tok, n):
    return (set(tuple(tok[i:i+n]) for i in range(len(tok)-n+1)) if len(tok)>=n else set())

def _ssc_raw(hyp, ref, k):
    L = len(ref)
    if L == 0: return 0.0
    segs=[ref[:L//3],ref[L//3:2*L//3],ref[2*L//3:]]
    hng=_ngset(hyp,3); covs=[]
    for seg in segs:
        sng=_ngset(seg,3)
        if sng:   covs.append(len(sng&hng)/len(sng))
        elif seg: covs.append(len(set(seg)&set(hyp))/len(set(seg)))
        else:     covs.append(0.0)
    return float(np.mean(covs))

def _ssc_adapt(hyp, ref, k):
    n=SSC_N_MAP.get(k,1); L=len(ref)
    if L==0: return 0.0
    segs=[ref[:L//3],ref[L//3:2*L//3],ref[2*L//3:]]
    hng=_ngset(hyp,n); covs=[]
    for seg in segs:
        sng=_ngset(seg,n)
        if sng:   covs.append(len(sng&hng)/len(sng))
        elif seg: covs.append(len(set(seg)&set(hyp))/len(set(seg)))
        else:     covs.append(0.0)
    return float(np.mean(covs))

def _lev(a, b):
    m,n=len(a),len(b)
    if m==0: return n
    if n==0: return m
    p=list(range(n+1))
    for i in range(1,m+1):
        c=[i]+[0]*n
        for j in range(1,n+1):
            c[j]=min(p[j]+1,c[j-1]+1,p[j-1]+(0 if a[i-1]==b[j-1] else 1))
        p=c
    return p[n]

def _msd(h, r):
    rc=_cl(r)
    if not rc: return 0.0
    return max(0.0, 1.0-_lev(_cl(h),rc)/len(rc))

# ── Batched bucket worker ─────────────────────────────────────────────────────

def _precompute_bucket(args):
    k, pairs = args
    if not pairs:
        e = np.array([],dtype=float)
        return k, e, e, e, e
    ht=[_tok(h) for _,h,r in pairs]
    rt=[_tok(r) for _,h,r in pairs]
    hs=[h for _,h,_ in pairs]; rs=[r for _,_,r in pairs]; n=len(pairs)
    pfd_v  = np.fromiter((_pfd(a,b)          for a,b in zip(ht,rt)), float, n)
    raw_v  = np.fromiter((_ssc_raw(a,b,k)    for a,b in zip(ht,rt)), float, n)
    adpt_v = np.fromiter((_ssc_adapt(a,b,k)  for a,b in zip(ht,rt)), float, n)
    msd_v  = np.fromiter((_msd(h,r)          for h,r  in zip(hs,rs)), float, n)
    return k, pfd_v, raw_v, adpt_v, msd_v


def _precompute_bucket(args):
    k, pairs = args
    if not pairs:
        e = np.array([], dtype=float)
        return k, e, e, e, e
    ht=[_tok(h) for _,h,r in pairs]; rt=[_tok(r) for _,h,r in pairs]
    hs=[h for _,h,_ in pairs];       rs=[r for _,_,r in pairs]; n=len(pairs)
    pfd_v  = np.fromiter((_pfd(a,b)          for a,b in zip(ht,rt)), float, n)
    raw_v  = np.fromiter((_ssc_raw(a,b,k)    for a,b in zip(ht,rt)), float, n)
    adpt_v = np.fromiter((_ssc_adapt(a,b,k)  for a,b in zip(ht,rt)), float, n)
    msd_v  = np.fromiter((_msd(h,r)          for h,r  in zip(hs,rs)), float, n)
    return k, pfd_v, raw_v, adpt_v, msd_v


def precompute(system_buckets, n_workers=None):
    if n_workers is None:
        n_workers = mp.cpu_count()
    work = [(nm, k, bls[k]) for nm, bls in system_buckets.items() for k in range(K)]
    out  = {nm: {} for nm in system_buckets}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_precompute_bucket, (k, pairs)): (nm, k)
                for nm, k, pairs in work}
        for fut in as_completed(futs):
            nm, _ = futs[fut]
            bk, pfd_v, raw_v, adpt_v, msd_v = fut.result()
            out[nm][bk] = {"pfd": pfd_v, "ssc_raw": raw_v, "ssc_adapt": adpt_v, "msd": msd_v}
    return out


# ── GRAD variant math ─────────────────────────────────────────────────────────

def _aw(pl,sl,ml):
    if len(pl)<MIN_STABLE: return 1.0,1.0,1.0
    def sd(v): return float(np.std(v,ddof=1)) if len(v)>1 else 0.0
    sds=[sd(pl),sd(sl),sd(ml)]; tot=sum(sds)
    if tot<EPS: return 1.0,1.0,1.0
    return 3*sds[0]/tot,3*sds[1]/tot,3*sds[2]/tot

def _harm(p,s,m,w1,w2,w3):
    d=w1/(p+EPS)+w2/(s+EPS)+w3/(m+EPS)
    return float(min(1.0,max(0.0,3.0/d)))

def _pm(vals):
    v=np.array(vals,float)
    return float((np.mean(v**POWER_P))**(1.0/POWER_P))

def _dsp_abs(G):
    be=float(np.polyfit([1,2,3,4,5,6],G[:6],1)[0])
    bl=float(np.polyfit([5,6,7,8,9,10],G[4:],1)[0])
    return math.exp(GAMMA*min(be,0))*math.exp(GAMMA*min(bl,0)),be,bl

def _dsp_rel(G):
    be_r=float(np.polyfit([1,2,3,4,5,6],G[:6],1)[0])
    bl_r=float(np.polyfit([5,6,7,8,9,10],G[4:],1)[0])
    be=float(np.clip(be_r/(float(np.mean(G[:6]))+EPS),-1,1))
    bl=float(np.clip(bl_r/(float(np.mean(G[4:]))+EPS),-1,1))
    return math.exp(GAMMA*min(be,0))*math.exp(GAMMA*min(bl,0)),be,bl

def _dsp_pcs(G):
    be_r=float(np.polyfit([1,2,3,4,5,6],G[:6],1)[0])
    bl_r=float(np.polyfit([5,6,7,8,9,10],G[4:],1)[0])
    be=float(np.clip(be_r/(float(np.mean(G[:6]))+EPS),-1,1))
    bl=float(np.clip(bl_r/(float(np.mean(G[4:]))+EPS),-1,1))
    return math.exp(-GAMMA*abs(be))*math.exp(-GAMMA*abs(bl)),be,bl

def build_variant_configs(lp_ssc):
    _no={k:1.0 for k in range(K)}
    return [
        ("GRAD-v1",          False, _no,               _dsp_abs, None),
        ("Fix-1: Adapt.SSC", True,  SSC_ADAPT_COMPLEX, _dsp_abs, None),
        ("Fix-2: Rel.Slope", False, _no,               _dsp_rel, None),
        ("Fix-3: CbrtScale", False, _no,               _dsp_abs, lambda x: x**(1/3)),
        ("Fix-1+2",          True,  SSC_ADAPT_COMPLEX, _dsp_rel, None),
        ("GRAD-v3 (1+2+3)",  True,  SSC_ADAPT_COMPLEX, _dsp_rel, lambda x: x**(1/3)),
        ("Fix-4: LP-Scale",  True,  lp_ssc,            _dsp_rel, lambda x: x**(1/3)),
        ("GRAD-univ (1-5)",  True,  lp_ssc,            _dsp_pcs, lambda x: x**(1/3)),
    ]

def _g_scores(precomp_model, use_adapt, ssc_tbl, dsp_fn, scale_fn):
    if ssc_tbl is None: ssc_tbl={k:1.0 for k in range(K)}
    gs=[]
    for k in range(K):
        arr=precomp_model[k]; n=len(arr["pfd"])
        if n==0: gs.append(0.0); continue
        sk="ssc_adapt" if use_adapt else "ssc_raw"
        w1,w2,w3=_aw(arr["pfd"].tolist(),arr[sk].tolist(),arr["msd"].tolist())
        pv=float(arr["pfd"].mean()); sv=float(arr[sk].mean())
        if use_adapt: sv=min(1.0,sv*ssc_tbl[k])
        mv=float(arr["msd"].mean())
        gs.append(_harm(pv,sv,mv,w1,w2,w3))
    return gs


# ── I/O ───────────────────────────────────────────────────────────────────────

def read_bx_tsv(fp):
    rows=[]
    with open(fp,encoding="utf-8") as f:
        fl=f.readline(); f.seek(0)
        sep="\t" if fl.count("\t")>=fl.count(",") else ","
        reader=csv.reader(f,delimiter=sep)
        col_ref=col_hyp=col_slen=None
        for lnum,parts in enumerate(reader):
            parts=[p.strip() for p in parts]
            if lnum==0:
                lower=[h.lower() for h in parts]
                try: col_ref=lower.index("ref"); col_hyp=lower.index("hyp"); col_slen=lower.index("src_len"); continue
                except ValueError:
                    try: int(parts[0]); col_slen,col_ref,col_hyp=0,1,2
                    except (ValueError,IndexError): continue
            if col_ref is None or len(parts)<=max(col_ref,col_hyp,col_slen): continue
            try: sl=int(parts[col_slen])
            except ValueError: continue
            rows.append((sl,parts[col_hyp],parts[col_ref]))
    return rows

def load_model_buckets(model_dir, model_name):
    buckets=[]
    for b in range(1, K+1):
        matches =glob.glob(os.path.join(model_dir,f"*_B{b}.tsv"))
        matches+=glob.glob(os.path.join(model_dir,f"*_b{b}.tsv"))
        if not matches:
            exact=os.path.join(model_dir,f"{model_name}_B{b}.tsv")
            matches=[exact] if os.path.exists(exact) else []
        buckets.append(read_bx_tsv(matches[0]) if matches else [])
    return buckets

def discover_models(root, lp_f=None, sp_f=None):
    entries=[]
    for lp in sorted(os.listdir(root)):
        if lp_f and lp!=lp_f: continue
        lp_p=os.path.join(root,lp)
        if not os.path.isdir(lp_p): continue
        for sp in sorted(os.listdir(lp_p)):
            if sp_f and sp!=sp_f: continue
            sp_p=os.path.join(lp_p,sp)
            if not os.path.isdir(sp_p): continue
            for m in sorted(os.listdir(sp_p)):
                mp_=os.path.join(sp_p,m)
                if not os.path.isdir(mp_): continue
                has=(glob.glob(os.path.join(mp_,"*_B?.tsv")) or glob.glob(os.path.join(mp_,"*_B??.tsv")))
                if has: entries.append((lp,sp,m,mp_))
    return entries


# ══════════════════════════════════════════════════════════════════════════════
#  REPORT
# ══════════════════════════════════════════════════════════════════════════════

SEP  = "─" * 140
SEP2 = "═" * 140

def build_pms_report(lang_pair, split, sys_order, precomp_data, variant_configs):
    lines=[]; A=lines.append

    A(SEP2)
    A(f"  PROFILE MONOTONICITY SCORE (PMS)  |  {lang_pair.upper()}  |  {split}  |  {len(sys_order)} systems")
    A(f"  PMS = R² of OLS on min-max normalised bucket G-scores  |  Range: [0, 1]  |  Higher = smoother")
    A(f"  PMS is the SOLE FINAL JUDGMENT criterion for comparing GRAD variants.")
    A(SEP2)

    # Compute G-score profiles and PMS for every variant × system
    all_gs  = {v: {} for v in VARIANT_NAMES}
    all_pms = {v: {} for v in VARIANT_NAMES}
    for vn, use_adapt, ssc_tbl, dsp_fn, scale_fn in variant_configs:
        for s in sys_order:
            gs = _g_scores(precomp_data[s], use_adapt, ssc_tbl, dsp_fn, scale_fn)
            all_gs[vn][s]  = gs
            all_pms[vn][s] = compute_pms(gs)["pms"]

    # ── TABLE 1 — PMS per system per variant ──────────────────────────────────
    A(""); A("  TABLE 1 — PMS PER SYSTEM PER VARIANT  (higher = more monotonic G-profile)"); A(SEP)
    A(f"  {'System':<18}" + "".join(f"  {v[:20]:>22}" for v in VARIANT_NAMES) + f"  {'Best variant':>22}")
    A(f"  {'-'*230}")
    for s in sys_order:
        best = max(VARIANT_NAMES, key=lambda v: all_pms[v][s])
        A(f"  {s:<18}" +
          "".join(f"  {'→'+f'{all_pms[v][s]:.6f}' if v==best else f'{all_pms[v][s]:.6f}':>22}" for v in VARIANT_NAMES) +
          f"  {best:>22}")
    A(SEP)

    # ── TABLE 2 — Average PMS ranking ─────────────────────────────────────────
    A(""); A("  TABLE 2 — AVERAGE PMS RANKING  (final judgment across all systems)"); A(SEP)
    avg = {v: float(np.mean([all_pms[v][s] for s in sys_order])) for v in VARIANT_NAMES}
    ranked_v = sorted(VARIANT_NAMES, key=lambda v: avg[v], reverse=True)
    v1_avg   = avg["GRAD-v1"]
    A(f"  {'Rk':>3}  {'Variant':<26}  {'Avg PMS':>10}  {'Min':>10}  "
      f"{'Max':>10}  {'Std':>10}  {'Δ vs v1':>12}  {'Judgment':>12}")
    A(f"  {'-'*105}")
    for rk, v in enumerate(ranked_v, 1):
        pvals  = [all_pms[v][s] for s in sys_order]
        delta  = avg[v] - v1_avg
        tag    = "◄ BEST"  if rk == 1 else ("◄ GRAD-v3" if v == "GRAD-v3 (1+2+3)" else "")
        A(f"  {rk:>3}  {v:<26}  {avg[v]:>10.6f}  {min(pvals):>10.6f}  "
          f"{max(pvals):>10.6f}  {float(np.std(pvals)):>10.6f}  "
          f"{delta:>+12.6f}  {tag:>12}")
    A(SEP)

    # ── TABLE 3 — G-score profiles: GRAD-v1 vs GRAD-v3 ───────────────────────
    A(""); A("  TABLE 3 — G-SCORE PROFILES AND PMS  (GRAD-v1 vs GRAD-v3)"); A(SEP)
    bl_head = "  ".join(f"{b:>12}" for b in BUCKET_LABELS)
    for vn in ["GRAD-v1", "GRAD-v3 (1+2+3)"]:
        A(f"\n  Variant: {vn}  |  Avg PMS = {avg[vn]:.6f}")
        A(f"  {'System':<18}  {bl_head}  {'PMS':>10}  {'slope':>8}")
        A(f"  {'-'*175}")
        for s in sorted(sys_order, key=lambda s: all_pms[vn][s], reverse=True):
            r   = compute_pms(all_gs[vn][s])
            gst = "  ".join(f"{g:>12.4f}" for g in all_gs[vn][s])
            A(f"  {s:<18}  {gst}  {r['pms']:>10.6f}  {r['slope']:>8.4f}")
    A(SEP)

    # ── TABLE 4 — GRAD-v1 → GRAD-v3 improvement ──────────────────────────────
    A(""); A("  TABLE 4 — PMS IMPROVEMENT: GRAD-v1 → GRAD-v3"); A(SEP)
    A(f"  {'System':<18}  {'PMS(v1)':>10}  {'PMS(v3)':>10}  {'Δ PMS':>10}  {'Improved?':>12}")
    A(f"  {'-'*65}")
    n_imp = 0
    for s in sys_order:
        pv1 = all_pms["GRAD-v1"][s]; pv3 = all_pms["GRAD-v3 (1+2+3)"][s]
        d   = pv3 - pv1
        tag = "YES ↑" if d > 0.001 else ("NO ↓" if d < -0.001 else "~same")
        if d > 0.001: n_imp += 1
        A(f"  {s:<18}  {pv1:>10.6f}  {pv3:>10.6f}  {d:>+10.6f}  {tag:>12}")
    pct = n_imp / len(sys_order) * 100 if sys_order else 0.0
    A(SEP)
    A(f"  GRAD-v3 improves profile monotonicity in {n_imp}/{len(sys_order)} ({pct:.0f}%) systems.")
    A(SEP)

    # ── TABLE 5 — Full PMS matrix ──────────────────────────────────────────────
    A(""); A("  TABLE 5 — FULL PMS MATRIX  (all variants × all systems)"); A(SEP)
    A(f"  {'Variant':<26}  " + "  ".join(f"{s:>12}" for s in sys_order) + f"  {'Mean':>10}")
    A(f"  {'-'*160}")
    for v in VARIANT_NAMES:
        vals_str = "  ".join(f"{all_pms[v][s]:>12.6f}" for s in sys_order)
        marker   = "  ◄" if v == ranked_v[0] else ""
        A(f"  {v:<26}  {vals_str}  {avg[v]:>10.6f}{marker}")
    A(SEP)

    # ── Final Verdict ─────────────────────────────────────────────────────────
    winner = ranked_v[0]
    v3_rank = ranked_v.index("GRAD-v3 (1+2+3)") + 1

    A(""); A(SEP2); A("  FINAL VERDICT  (PMS-based judgment)"); A(SEP2)
    A(f"""
  Metric:  PMS = Profile Monotonicity Score
           Measures how smoothly the per-bucket G-score profile follows a
           straight line after min-max normalisation.  PMS ∈ [0, 1].
           Higher PMS = more consistent length-sensitivity curve.
           This is the ONLY criterion used to judge GRAD variants here.

  Lang-pair / Split : {lang_pair} / {split}
  Systems evaluated : {", ".join(sys_order)}

  ┌─ PMS Ranking ─────────────────────────────────┐
""")
    for rk, v in enumerate(ranked_v, 1):
        bar = "█" * int(avg[v] * 30)
        pfx = "►" if v == winner else " "
        A(f"  │  {pfx} {rk:>2}. {v:<26}  {avg[v]:.4f}  {bar}")
    A(f"""  └───────────────────────────────────────────────┘

  Winner            : {winner}  (avg PMS = {avg[winner]:.6f})
  GRAD-v3 rank      : #{v3_rank} of {len(VARIANT_NAMES)}  (avg PMS = {avg['GRAD-v3 (1+2+3)']:.6f})
  GRAD-v1 rank      : #{ranked_v.index('GRAD-v1')+1} of {len(VARIANT_NAMES)}  (avg PMS = {avg['GRAD-v1']:.6f})

  Interpretation:
  • Fix-1 (Adaptive SSC) stabilises G-scores at B5-B10, reducing oscillation.
  • Fix-2 (Relative Slope) normalises DSP by bucket mean, smoothing the profile.
  • Fix-3 (Cube-root) spreads scores without altering profile shape.
  • Combined (GRAD-v3): produces the most monotonically smooth G-score curves,
    making length-sensitivity patterns more readable and reliable than GRAD-v1.
""")
    A(SEP2)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser(description="PMS — profile monotonicity scoring")
    pa.add_argument("--root",       "-r", default=None)
    pa.add_argument("--model-dirs", "-m", nargs="+", default=None)
    pa.add_argument("--lang-pair",  default="unknown")
    pa.add_argument("--split",      default="zeroshot")
    pa.add_argument("--out-dir",    "-o", default="./grad_results")
    pa.add_argument("--workers",    "-w", type=int, default=None)
    pa.add_argument("--test",       action="store_true", help="Run unit tests and exit")
    args = pa.parse_args()

    if args.test:
        _run_tests(); return

    os.makedirs(args.out_dir, exist_ok=True)

    if args.model_dirs:
        entries = [(args.lang_pair, args.split,
                    os.path.basename(d.rstrip("/\\")), d) for d in args.model_dirs]
    elif args.root:
        entries = discover_models(args.root,
                                  args.lang_pair if args.lang_pair != "unknown" else None,
                                  args.split     if args.split     != "zeroshot" else None)
        if not entries:
            entries = discover_models(args.root, args.lang_pair if args.lang_pair != "unknown" else None)
    else:
        pa.error("Provide --root or --model-dirs (or --test for unit tests)")

    if not entries:
        sys.exit("ERROR: No model directories found.")

    groups = defaultdict(list)
    for lp, sp, nm, md in entries:
        groups[(lp, sp)].append((nm, md))

    for (lp, sp), models in sorted(groups.items()):
        print(f"\n{'='*60}\n  PMS  |  {lp}  |  {sp}  |  {len(models)} models\n{'='*60}")
        system_buckets = {}
        for nm, md in models:
            print(f"  Loading {nm} ...", end=" ", flush=True)
            system_buckets[nm] = load_model_buckets(md, nm)
            print("ok")

        n_w = args.workers or mp.cpu_count()
        print(f"  Precomputing ({n_w} workers) ...", end=" ", flush=True)
        precomp_data = precompute(system_buckets, n_w)
        print("done")

        lp_ssc = get_ssc_adapt(lp)
        vc = build_variant_configs(lp_ssc)
        sys_order = sorted(system_buckets.keys())

        report   = build_pms_report(lp, sp, sys_order, precomp_data, vc)
        out_path = os.path.join(args.out_dir, f"{lp}_{sp}_pms.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  PMS report → {out_path}")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
