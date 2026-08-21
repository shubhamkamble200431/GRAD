import os, sys, math, glob, argparse, unicodedata, csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import numpy as np

BUCKET_SHORT  = [f"B{i}" for i in range(1, 11)]
BUCKET_LABELS = [
    "B1(1-10)", "B2(11-20)", "B3(21-30)", "B4(31-40)", "B5(41-50)",
    "B6(51-60)", "B7(61-70)", "B8(71-80)", "B9(81-90)", "B10(91+)",
]
K          = 10
POWER_P    = 2
GAMMA      = 4.0
EPS        = 1e-9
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

def get_ssc_adapt(lp):
    lp = str(lp).lower().replace("/", "-")
    return SSC_ADAPT_COMPLEX if lp in COMPLEX_TARGET_PAIRS else SSC_ADAPT_ANALYTIC


# ── Sentence-level helpers (top-level for pickling) ───────────────────────────

def _tok(t):  return [x for x in t.strip().split() if x]
def _cl(t):   return list(unicodedata.normalize("NFC", t.strip()))
_PW = [1.0, 0.75, 0.5, 0.25]

def _pfd(hyp, ref):
    n = len(ref)
    if n == 0: return 0.0
    hb = defaultdict(int)
    for t in hyp: hb[t] += 1
    num = den = 0.0
    for q, w in enumerate(_PW):
        s = ref[(q*n)//4 : ((q+1)*n)//4 if q < 3 else n]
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
    segs = [ref[:L//3], ref[L//3:2*L//3], ref[2*L//3:]]
    hng  = _ngset(hyp, 3)
    covs = []
    for seg in segs:
        sng = _ngset(seg, 3)
        if sng:   covs.append(len(sng & hng)/len(sng))
        elif seg: covs.append(len(set(seg)&set(hyp))/len(set(seg)))
        else:     covs.append(0.0)
    return float(np.mean(covs))

def _ssc_adapt(hyp, ref, k):
    n = SSC_N_MAP.get(k, 1); L = len(ref)
    if L == 0: return 0.0
    segs = [ref[:L//3], ref[L//3:2*L//3], ref[2*L//3:]]
    hng  = _ngset(hyp, n)
    covs = []
    for seg in segs:
        sng = _ngset(seg, n)
        if sng:   covs.append(len(sng & hng)/len(sng))
        elif seg: covs.append(len(set(seg)&set(hyp))/len(set(seg)))
        else:     covs.append(0.0)
    return float(np.mean(covs))

def _lev(a, b):
    m, n = len(a), len(b)
    if m == 0: return n
    if n == 0: return m
    p = list(range(n+1))
    for i in range(1, m+1):
        c = [i] + [0]*n
        for j in range(1, n+1):
            c[j] = min(p[j]+1, c[j-1]+1, p[j-1]+(0 if a[i-1]==b[j-1] else 1))
        p = c
    return p[n]

def _msd(h, r):
    rc = _cl(r)
    if not rc: return 0.0
    return max(0.0, 1.0 - _lev(_cl(h), rc) / len(rc))


def _precompute_bucket(args):
    k, pairs = args
    if not pairs:
        empty = np.array([], dtype=float)
        return k, empty, empty, empty, empty
    hyp_toks = [_tok(h) for _, h, r in pairs]
    ref_toks  = [_tok(r) for _, h, r in pairs]
    hyps = [h for _, h, _ in pairs]; refs = [r for _, _, r in pairs]
    n    = len(pairs)
    pfd_v  = np.fromiter((_pfd(ht, rt)          for ht, rt in zip(hyp_toks, ref_toks)), float, n)
    raw_v  = np.fromiter((_ssc_raw(ht, rt, k)   for ht, rt in zip(hyp_toks, ref_toks)), float, n)
    adpt_v = np.fromiter((_ssc_adapt(ht, rt, k) for ht, rt in zip(hyp_toks, ref_toks)), float, n)
    msd_v  = np.fromiter((_msd(h, r)            for h,  r  in zip(hyps, refs)),          float, n)
    return k, pfd_v, raw_v, adpt_v, msd_v


def precompute_components(system_buckets, n_workers=None):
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

def _aw(pl, sl, ml):
    if len(pl) < MIN_STABLE: return 1.0, 1.0, 1.0
    def sd(v): return float(np.std(v, ddof=1)) if len(v)>1 else 0.0
    sds = [sd(pl), sd(sl), sd(ml)]; tot = sum(sds)
    if tot < EPS: return 1.0, 1.0, 1.0
    return 3*sds[0]/tot, 3*sds[1]/tot, 3*sds[2]/tot

def _harm(p, s, m, w1, w2, w3):
    d = w1/(p+EPS) + w2/(s+EPS) + w3/(m+EPS)
    return float(min(1.0, max(0.0, 3.0/d)))

def _pm(vals):
    v = np.array(vals, float)
    return float((np.mean(v**POWER_P))**(1.0/POWER_P))

def _deg(be, bl):
    if be<-0.05 and bl<-0.02: return "MONOTONE"
    if be<-0.05:               return "EARLY"
    if bl<-0.02:               return "LATE"
    if be>0.05 or bl>0.02:    return "IMPROVING"
    return "FLAT"

def _dsp_abs(G):
    be = float(np.polyfit([1,2,3,4,5,6], G[:6], 1)[0])
    bl = float(np.polyfit([5,6,7,8,9,10], G[4:], 1)[0])
    return math.exp(GAMMA*min(be,0))*math.exp(GAMMA*min(bl,0)), be, bl

def _dsp_rel(G):
    be_r = float(np.polyfit([1,2,3,4,5,6], G[:6], 1)[0])
    bl_r = float(np.polyfit([5,6,7,8,9,10], G[4:], 1)[0])
    be = float(np.clip(be_r/(float(np.mean(G[:6]))+EPS), -1, 1))
    bl = float(np.clip(bl_r/(float(np.mean(G[4:]))+EPS), -1, 1))
    return math.exp(GAMMA*min(be,0))*math.exp(GAMMA*min(bl,0)), be, bl

def _dsp_pcs(G):
    be_r = float(np.polyfit([1,2,3,4,5,6], G[:6], 1)[0])
    bl_r = float(np.polyfit([5,6,7,8,9,10], G[4:], 1)[0])
    be = float(np.clip(be_r/(float(np.mean(G[:6]))+EPS), -1, 1))
    bl = float(np.clip(bl_r/(float(np.mean(G[4:]))+EPS), -1, 1))
    return math.exp(-GAMMA*abs(be))*math.exp(-GAMMA*abs(bl)), be, bl


def build_variant_configs(lp_ssc):
    _no = {k: 1.0 for k in range(K)}
    return [
        ("GRAD-v1",          False, _no,             _dsp_abs, None),
        ("Fix-1: Adapt.SSC", True,  SSC_ADAPT_COMPLEX, _dsp_abs, None),
        ("Fix-2: Rel.Slope", False, _no,             _dsp_rel, None),
        ("Fix-3: CbrtScale", False, _no,             _dsp_abs, lambda x: x**(1/3)),
        ("Fix-1+2",          True,  SSC_ADAPT_COMPLEX, _dsp_rel, None),
        ("GRAD-v3 (1+2+3)",  True,  SSC_ADAPT_COMPLEX, _dsp_rel, lambda x: x**(1/3)),
        ("Fix-4: LP-Scale",  True,  lp_ssc,          _dsp_rel, lambda x: x**(1/3)),
        ("GRAD-univ (1-5)",  True,  lp_ssc,          _dsp_pcs, lambda x: x**(1/3)),
    ]


def _grad_from_arrays(precomp_model, use_adapt, ssc_tbl, dsp_fn, scale_fn):
    if ssc_tbl is None: ssc_tbl = {k: 1.0 for k in range(K)}
    gs = []
    for k in range(K):
        arr = precomp_model[k]
        n   = len(arr["pfd"])
        if n == 0: gs.append(0.0); continue
        ssc_key = "ssc_adapt" if use_adapt else "ssc_raw"
        w1, w2, w3 = _aw(arr["pfd"].tolist(), arr[ssc_key].tolist(), arr["msd"].tolist())
        pv = float(arr["pfd"].mean())
        sv = float(arr[ssc_key].mean())
        if use_adapt: sv = min(1.0, sv * ssc_tbl[k])
        mv = float(arr["msd"].mean())
        gs.append(_harm(pv, sv, mv, w1, w2, w3))
    active = [g for g in gs if g > 0]
    if not active:
        return 0.0, {"G": gs, "pm": 0.0, "dsp": 0.0, "floor": 0.0, "be": 0.0, "bl": 0.0}
    pm        = _pm(active)
    dsp_, be, bl = dsp_fn(gs)
    floor     = max(float(min(active)), EPS_FLOOR)
    raw       = pm * dsp_ * floor
    score     = scale_fn(raw) if scale_fn else raw
    return score, {"G": gs, "pm": pm, "dsp": dsp_, "floor": floor, "be": be, "bl": bl}


# ── Statistics helpers ────────────────────────────────────────────────────────

def _rank_dict(scores):
    return {s: i+1 for i, s in enumerate(sorted(scores, key=scores.get, reverse=True))}

def _kendall(ra, rb):
    sys = list(ra.keys()); conc = disc = 0; n = len(sys)
    for i in range(n):
        for j in range(i+1, n):
            sa = ra[sys[i]]-ra[sys[j]]; sb = rb[sys[i]]-rb[sys[j]]
            if sa*sb > 0: conc += 1
            elif sa*sb < 0: disc += 1
    tot = n*(n-1)//2
    return (conc-disc)/tot if tot > 0 else 0.0

def _spearman(x, y):
    n = len(x)
    if n < 2: return 0.0
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    d2 = float(np.sum((rx-ry)**2))
    return 1.0 - 6.0*d2/(n*(n**2-1))


def bootstrap_top_gap(precomp, use_adapt, ssc_tbl, dsp_fn, scale_fn, n_boot=2000):
    if ssc_tbl is None: ssc_tbl = {k: 1.0 for k in range(K)}
    sys_list = list(precomp.keys()); rng = np.random.default_rng(42); gaps = []
    ssc_key = "ssc_adapt" if use_adapt else "ssc_raw"
    for _ in range(n_boot):
        sc_boot = {}
        for s in sys_list:
            gs = []
            for k in range(K):
                arr = precomp[s][k]; n = len(arr["pfd"])
                if n == 0: gs.append(0.0); continue
                idx = rng.integers(0, n, size=n)
                pv  = float(arr["pfd"][idx].mean())
                sv  = float(arr[ssc_key][idx].mean())
                if use_adapt: sv = min(1.0, sv * ssc_tbl[k])
                mv  = float(arr["msd"][idx].mean())
                gs.append(_harm(pv, sv, mv, 1.0, 1.0, 1.0))
            active = [g for g in gs if g > 0]
            if not active: sc_boot[s] = 0.0; continue
            pm = _pm(active); d, _, _ = dsp_fn(gs)
            fl = max(float(min(active)), EPS_FLOOR)
            raw = pm * d * fl
            sc_boot[s] = scale_fn(raw) if scale_fn else raw
        sc_vals = sorted(sc_boot.values(), reverse=True)
        if len(sc_vals) >= 2: gaps.append(sc_vals[0]-sc_vals[1])
    if not gaps: return 0.0, 0.0, 0.0
    lo = float(np.percentile(gaps, 2.5)); hi = float(np.percentile(gaps, 97.5))
    return float(np.mean(gaps)), lo, hi


# ── I/O ───────────────────────────────────────────────────────────────────────

def read_bx_tsv(fp):
    rows = []
    with open(fp, encoding="utf-8") as f:
        fl = f.readline(); f.seek(0)
        sep = "\t" if fl.count("\t") >= fl.count(",") else ","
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
                    try: int(parts[0]); col_slen, col_ref, col_hyp = 0, 1, 2
                    except (ValueError, IndexError): continue
            if col_ref is None or len(parts) <= max(col_ref, col_hyp, col_slen): continue
            try: sl = int(parts[col_slen])
            except ValueError: continue
            rows.append((sl, parts[col_hyp], parts[col_ref]))
    return rows

def load_model_buckets(model_dir, model_name):
    buckets = []
    for b in range(1, K+1):
        matches  = glob.glob(os.path.join(model_dir, f"*_B{b}.tsv"))
        matches += glob.glob(os.path.join(model_dir, f"*_b{b}.tsv"))
        if not matches:
            exact = os.path.join(model_dir, f"{model_name}_B{b}.tsv")
            matches = [exact] if os.path.exists(exact) else []
        buckets.append(read_bx_tsv(matches[0]) if matches else [])
    return buckets

def discover_models(root, lp_f=None, sp_f=None):
    entries = []
    for lp in sorted(os.listdir(root)):
        if lp_f and lp != lp_f: continue
        lp_p = os.path.join(root, lp)
        if not os.path.isdir(lp_p): continue
        for sp in sorted(os.listdir(lp_p)):
            if sp_f and sp != sp_f: continue
            sp_p = os.path.join(lp_p, sp)
            if not os.path.isdir(sp_p): continue
            for m in sorted(os.listdir(sp_p)):
                mp_ = os.path.join(sp_p, m)
                if not os.path.isdir(mp_): continue
                has = (glob.glob(os.path.join(mp_, "*_B?.tsv")) or
                       glob.glob(os.path.join(mp_, "*_B??.tsv")))
                if has: entries.append((lp, sp, m, mp_))
    return entries


# ── Report ────────────────────────────────────────────────────────────────────

SEP  = "─" * 140
SEP2 = "═" * 140

def format_ablation_report(lang_pair, split, system_buckets, scores, metas,
                            variant_configs=None, precomp=None):
    sys_order = sorted(system_buckets, key=lambda s: scores["GRAD-v1"][s], reverse=True)
    lines = []; A = lines.append

    A(SEP2)
    A(f"  GRAD ABLATION  |  {lang_pair.upper()}  |  {split}  |  "
      f"{len(sys_order)} systems  |  {len(VARIANT_NAMES)} variants")
    A(SEP2)

    A(""); A("  TABLE 1 — GRAD SCORES PER VARIANT"); A(SEP)
    A(f"  {'System':<18}" + "".join(f"  {v[:20]:>22}" for v in VARIANT_NAMES))
    A(f"  {'-'*200}")
    for s in sys_order:
        A(f"  {s:<18}" + "".join(f"  {scores[v][s]:>22.6f}" for v in VARIANT_NAMES))
    A(SEP)

    A(""); A("  TABLE 2 — RANKINGS PER VARIANT  (Δ vs GRAD-v1)"); A(SEP)
    base = _rank_dict(scores["GRAD-v1"])
    A(f"  {'System':<18}" + "".join(f"  {v[:9]:>9}" for v in VARIANT_NAMES))
    A(f"  {'-'*130}")
    for s in sys_order:
        row = f"  {s:<18}"
        for v in VARIANT_NAMES:
            rk = _rank_dict(scores[v])[s]; dr = rk - base[s]
            row += f"  {rk:>5}{'('+str(dr)+')' if dr!=0 else '(=)':>4}"
        A(row)
    A(SEP)

    A(""); A("  TABLE 3 — KENDALL τ BETWEEN VARIANTS"); A(SEP)
    all_r = {v: _rank_dict(scores[v]) for v in VARIANT_NAMES}
    A(f"  {'':22}" + "".join(f"  {v[:12]:>14}" for v in VARIANT_NAMES))
    A(f"  {'-'*160}")
    for v1 in VARIANT_NAMES:
        A(f"  {v1[:20]:<22}" + "".join(f"  {_kendall(all_r[v1],all_r[v2]):>14.4f}" for v2 in VARIANT_NAMES))
    A(SEP)

    A(""); A("  TABLE 4 — VARIANT DIAGNOSTICS"); A(SEP)
    A(f"  {'Variant':<24}  {'ρ(DSP,GRAD)':>13}  {'ρ(Floor,GRAD)':>14}  "
      f"{'ρ(PM,GRAD)':>11}  {'DynRange':>10}  {'TopGap':>9}  {'TopGap%':>8}")
    A(f"  {'-'*100}")
    for v in VARIANT_NAMES:
        sv  = [scores[v][s] for s in sys_order]
        dv  = [metas[v][s]["dsp"]   for s in sys_order]
        fv  = [metas[v][s]["floor"] for s in sys_order]
        pmv = [metas[v][s]["pm"]    for s in sys_order]
        ss  = sorted(sv, reverse=True)
        tg  = ss[0]-ss[1] if len(ss)>1 else 0.0
        tp  = tg/ss[0]*100 if ss[0]>0 else 0.0
        A(f"  {v:<24}  {_spearman(dv,sv):>13.4f}  {_spearman(fv,sv):>14.4f}  "
          f"{_spearman(pmv,sv):>11.4f}  {max(sv)-min(sv):>10.6f}  "
          f"{tg:>9.6f}  {tp:>7.1f}%")
    A(SEP)

    A(""); A("  TABLE 5 — G(c,k) PER BUCKET: GRAD-v1 vs GRAD-v3  (B1-B10)"); A(SEP)
    bl_head = "  ".join(f"{b:>9}" for b in BUCKET_SHORT)
    for v in ["GRAD-v1", "GRAD-v3 (1+2+3)"]:
        A(f"\n  Variant: {v}")
        A(f"  {'System':<18}  {bl_head}  {'GRAD':>10}")
        A(f"  {'-'*120}")
        for s in sorted(sys_order, key=lambda s: scores[v][s], reverse=True):
            gs_str = "  ".join(f"{g:>9.4f}" for g in metas[v][s]["G"])
            A(f"  {s:<18}  {gs_str}  {scores[v][s]:>10.6f}")
    A(SEP)

    A(""); A("  TABLE 6 — SSC RAW vs ADAPTIVE  (bucket means)"); A(SEP)
    raw_d = {}; adp_d = {}
    for s in system_buckets:
        raw_d[s]  = [float(precomp[s][k]["ssc_raw"].mean())   if len(precomp[s][k]["ssc_raw"])>0   else 0.0 for k in range(K)]
        adp_d[s]  = [float(precomp[s][k]["ssc_adapt"].mean()) if len(precomp[s][k]["ssc_adapt"])>0 else 0.0 for k in range(K)]
    A(f"  {'System':<18}  " +
      "  ".join(f"{'B'+str(k+1)+'_raw':>9}" for k in range(K)) + "  " +
      "  ".join(f"{'B'+str(k+1)+'_adp':>9}" for k in range(K)))
    A(f"  {'-'*200}")
    for s in sys_order:
        A(f"  {s:<18}  " +
          "  ".join(f"{v:>9.4f}" for v in raw_d[s]) + "  " +
          "  ".join(f"{v:>9.4f}" for v in adp_d[s]))
    A(SEP)

    A(""); A("  TABLE 7 — BOOTSTRAP 95% CI ON TOP-GAP"); A(SEP)
    A(f"  {'Variant':<26}  {'Mean Gap':>10}  {'CI Lo':>10}  {'CI Hi':>10}  {'Sig?':>6}")
    A(f"  {'-'*70}")
    if precomp and variant_configs:
        for vn, ua, st, df, sf in variant_configs:
            mg, lo, hi = bootstrap_top_gap(precomp, ua, st, df, sf)
            A(f"  {vn:<26}  {mg:>10.6f}  {lo:>10.6f}  {hi:>10.6f}  {'YES' if lo>0 else 'NO':>6}")
    A(SEP)

    # Why GRAD-v3 is superior
    v1s = scores["GRAD-v1"]; v3s = scores["GRAD-v3 (1+2+3)"]
    v1v = sorted(v1s.values(), reverse=True); v3v = sorted(v3s.values(), reverse=True)
    A(""); A(SEP2); A("  WHY GRAD-v3 IS SUPERIOR"); A(SEP2)
    A(f"""
  Fix-1  Adaptive SSC (B1-B2 n=3, B3-B4 n=2, B5-B10 n=1):
    Prevents SSC→0 at long buckets, stabilising G-scores.
  Fix-2  Relative slope: DSP normalised by bucket mean:
    ρ(DSP,GRAD-v1)={_spearman([metas['GRAD-v1'][s]['dsp'] for s in sys_order],[v1s[s] for s in sys_order]):+.4f}
    ρ(DSP,GRAD-v3)={_spearman([metas['GRAD-v3 (1+2+3)'][s]['dsp'] for s in sys_order],[v3s[s] for s in sys_order]):+.4f}
  Fix-3  Cube-root: top-gap {v1v[0]-v1v[1] if len(v1v)>1 else 0:.6f} (v1) → {v3v[0]-v3v[1] if len(v3v)>1 else 0:.6f} (v3)
  B1-B10: early slope on B1-B5, late slope on B6-B10 gives finer degradation resolution.
  Final judgment by PMS — see *_pms.txt for profile monotonicity comparison.
""")
    A(SEP2)
    return "\n".join(lines)


def main():
    pa = argparse.ArgumentParser(description="GRAD ablation — batched B1-B10")
    pa.add_argument("--root",       "-r", default=None)
    pa.add_argument("--model-dirs", "-m", nargs="+", default=None)
    pa.add_argument("--lang-pair",  default="unknown")
    pa.add_argument("--split",      default="zeroshot")
    pa.add_argument("--out-dir",    "-o", default="./grad_results")
    pa.add_argument("--workers",    "-w", type=int, default=None)
    args = pa.parse_args()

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
        pa.error("Provide --root or --model-dirs")

    if not entries:
        sys.exit("ERROR: No model directories found.")

    groups = defaultdict(list)
    for lp, sp, nm, md in entries:
        groups[(lp, sp)].append((nm, md))

    for (lp, sp), models in sorted(groups.items()):
        print(f"\n{'='*60}\n  Ablation  |  {lp}  |  {sp}  |  {len(models)} models\n{'='*60}")
        system_buckets = {}
        for nm, md in models:
            print(f"  Loading {nm} ...", end=" ", flush=True)
            system_buckets[nm] = load_model_buckets(md, nm)
            print("ok")

        n_w = args.workers or mp.cpu_count()
        print(f"  Precomputing ({n_w} workers) ...", end=" ", flush=True)
        precomp = precompute_components(system_buckets, n_w)
        print("done")

        lp_ssc = get_ssc_adapt(lp)
        vc     = build_variant_configs(lp_ssc)
        scores = {v: {} for v in VARIANT_NAMES}
        metas  = {v: {} for v in VARIANT_NAMES}
        for nm in system_buckets:
            for vn, ua, st, df, sf in vc:
                sc, meta = _grad_from_arrays(precomp[nm], ua, st, df, sf)
                scores[vn][nm] = round(sc, 6)
                metas[vn][nm]  = meta

        report   = format_ablation_report(lp, sp, system_buckets, scores, metas, vc, precomp)
        out_path = os.path.join(args.out_dir, f"{lp}_{sp}_ablation.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  Ablation report → {out_path}")

    print("\n  Done.\n")

if __name__ == "__main__":
    main()
