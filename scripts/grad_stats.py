import os, sys, math, glob, argparse, unicodedata, csv
from collections import defaultdict, Counter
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
N_BOOT     = 2000

SSC_N_MAP = {0: 3, 1: 3, 2: 2, 3: 2, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1}
SSC_ADAPT_COMPLEX  = {0: 1.0, 1: 1.0, 2: 1.5, 3: 1.5,
                      4: 2.5, 5: 2.5, 6: 2.5, 7: 2.5, 8: 2.5, 9: 2.5}
SSC_ADAPT_ANALYTIC = {k: 1.0 for k in range(K)}
COMPLEX_TARGET_PAIRS = {"san-hin", "san_hin", "sa-hi", "sa_hi"}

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
        s = ref[(q*n)//4:((q+1)*n)//4 if q < 3 else n]
        if not s: continue
        sb = defaultdict(int)
        for t in s: sb[t] += 1
        num += w * sum(min(sb[t], hb[t]) for t in sb) / len(s)
        den += w
    return num / den if den else 0.0

def _ngset(tok, n):
    return (set(tuple(tok[i:i+n]) for i in range(len(tok)-n+1)) if len(tok)>=n else set())

def _ssc(hyp, ref, k):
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
        c = [i]+[0]*n
        for j in range(1, n+1):
            c[j] = min(p[j]+1, c[j-1]+1, p[j-1]+(0 if a[i-1]==b[j-1] else 1))
        p = c
    return p[n]

def _msd(h, r):
    rc = _cl(r)
    if not rc: return 0.0
    return max(0.0, 1.0 - _lev(_cl(h), rc) / len(rc))

def _ngrams(tok, n):
    return Counter(tuple(tok[i:i+n]) for i in range(len(tok)-n+1))

def _sent_bleu(ht, rt, max_n=4, sm=1.0):
    if not ht or not rt: return 0.0
    bp = math.exp(1-len(rt)/len(ht)) if len(ht)<len(rt) else 1.0
    ls = 0.0
    for n in range(1, max_n+1):
        hg = _ngrams(ht, n); rg = _ngrams(rt, n)
        cl = sum(min(c, rg[ng]) for ng, c in hg.items())
        tot = max(len(ht)-n+1, 0)
        pr = (cl+sm)/(tot+sm) if tot>0 else 0.0
        if pr > 0: ls += math.log(pr)/max_n
    return bp * math.exp(ls)

def _char_ng(text, n):
    s = text.replace(" ", "")
    return Counter(s[i:i+n] for i in range(len(s)-n+1))

def _sent_chrf(h, r, max_n=6, beta=2.0):
    if not h.strip() or not r.strip(): return 0.0
    precs=[]; recs=[]
    for n in range(1, max_n+1):
        hg = _char_ng(h, n); rg = _char_ng(r, n)
        m  = sum(min(c, rg[ng]) for ng, c in hg.items())
        precs.append(m/sum(hg.values()) if hg else 0.0)
        recs.append( m/sum(rg.values()) if rg else 0.0)
    P = float(np.mean(precs)); R = float(np.mean(recs))
    if P+R < EPS: return 0.0
    return (1+beta**2)*P*R/(beta**2*P+R)


# ── BLEU/chrF bucket worker (CPU, top-level for pickling) ────────────────────

def _bleu_chrf_bucket(args):
    """Compute sentence BLEU and chrF arrays for one bucket (CPU)."""
    k, pairs = args
    if not pairs:
        e = np.array([], dtype=float)
        return k, e, e
    ht = [_tok(h) for _, h, r in pairs]
    rt = [_tok(r) for _, h, r in pairs]
    hs = [h for _, h, _ in pairs]
    rs = [r for _, _, r in pairs]
    n  = len(pairs)
    bleu_v = np.fromiter((_sent_bleu(a, b) for a, b in zip(ht, rt)), float, n)
    chrf_v = np.fromiter((_sent_chrf(h, r) for h, r  in zip(hs, rs)), float, n)
    return k, bleu_v, chrf_v


def _aw(pl, sl, ml):
    if len(pl) < MIN_STABLE: return 1.0, 1.0, 1.0
    def sd(v): return float(np.std(v, ddof=1)) if len(v)>1 else 0.0
    sds = [sd(pl), sd(sl), sd(ml)]; tot = sum(sds)
    if tot < EPS: return 1.0, 1.0, 1.0
    return 3*sds[0]/tot, 3*sds[1]/tot, 3*sds[2]/tot

def _harm(p, s, m, w1, w2, w3):
    d = w1/(p+EPS)+w2/(s+EPS)+w3/(m+EPS)
    return float(min(1.0, max(0.0, 3.0/d)))

def _dsp_pcs(G):
    be_r = float(np.polyfit([1,2,3,4,5,6], G[:6], 1)[0])
    bl_r = float(np.polyfit([5,6,7,8,9,10], G[4:], 1)[0])
    be = float(np.clip(be_r/(float(np.mean(G[:6]))+EPS), -1, 1))
    bl = float(np.clip(bl_r/(float(np.mean(G[4:]))+EPS), -1, 1))
    return math.exp(-GAMMA*abs(be))*math.exp(-GAMMA*abs(bl)), be, bl

def _deg(be, bl):
    if be<-0.05 and bl<-0.02: return "MONOTONE"
    if be<-0.05:               return "EARLY"
    if bl<-0.02:               return "LATE"
    if be>0.05 or bl>0.02:    return "IMPROVING"
    return "FLAT"


def _bucket_worker_stats(args):
    k, pairs, ssc_adapt_table = args
    if not pairs:
        empty = np.array([], dtype=float)
        return k, empty, empty, empty, empty, empty
    ht = [_tok(h) for _, h, r in pairs]; rt = [_tok(r) for _, h, r in pairs]
    hs = [h for _, h, _ in pairs];       rs = [r for _, _, r in pairs]
    n  = len(pairs); sc = ssc_adapt_table[k]
    pfd_v  = np.fromiter((_pfd(a, b)                 for a, b in zip(ht, rt)), float, n)
    ssc_v  = np.fromiter((min(1.0, _ssc(a, b, k)*sc) for a, b in zip(ht, rt)), float, n)
    msd_v  = np.fromiter((_msd(h, r)                 for h, r  in zip(hs, rs)), float, n)
    bleu_v = np.fromiter((_sent_bleu(a, b)           for a, b in zip(ht, rt)), float, n)
    chrf_v = np.fromiter((_sent_chrf(h, r)           for h, r  in zip(hs, rs)), float, n)
    return k, pfd_v, ssc_v, msd_v, bleu_v, chrf_v


def compute_grad_batched(bucket_lists, ssc_adapt_table=None, n_workers=None):
    if ssc_adapt_table is None: ssc_adapt_table = SSC_ADAPT_ANALYTIC
    if n_workers is None:       n_workers = min(mp.cpu_count(), K)

    work = [(k, bucket_lists[k], ssc_adapt_table) for k in range(K)]
    results = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_bucket_worker_stats, w): w[0] for w in work}
        for fut in as_completed(futs):
            k, pfd_v, ssc_v, msd_v, bleu_v, chrf_v = fut.result()
            results[k] = (pfd_v, ssc_v, msd_v, bleu_v, chrf_v)

    bd = []; gs = []; bleu_bk = []; chrf_bk = []
    for k in range(K):
        pfd_v, ssc_v, msd_v, bleu_v, chrf_v = results[k]
        n = len(pfd_v)
        bleu_bk.append(float(bleu_v.mean()) if n > 0 else 0.0)
        chrf_bk.append(float(chrf_v.mean()) if n > 0 else 0.0)
        if n == 0:
            bd.append({"n":0,"pfd":0.0,"ssc":0.0,"msd":0.0,"w1":1.0,"w2":1.0,"w3":1.0,"G":0.0})
            gs.append(0.0); continue
        w1, w2, w3 = _aw(pfd_v.tolist(), ssc_v.tolist(), msd_v.tolist())
        pv=float(pfd_v.mean()); sv=float(ssc_v.mean()); mv=float(msd_v.mean())
        g = _harm(pv, sv, mv, w1, w2, w3)
        bd.append({"n":n,"pfd":round(pv,4),"ssc":round(sv,4),"msd":round(mv,4),
                   "w1":round(w1,4),"w2":round(w2,4),"w3":round(w3,4),"G":round(g,6)})
        gs.append(g)

    active = [g for g, b in zip(gs, bd) if b["n"]>0]
    if not active:
        return 0.0, bd, gs, {}, bleu_bk, chrf_bk, []

    pm_      = float((np.mean([v**POWER_P for v in active]))**(1/POWER_P))
    dsp_, be, bl = _dsp_pcs(gs)
    fl       = max(float(min(g for g, b in zip(gs, bd) if b["n"]>=max(1,MIN_STABLE//4))), EPS_FLOOR)
    grad     = (pm_*dsp_*fl)**(1/3)

    # Flat sentence-level scores for significance tests
    flat_g = []
    for k in range(K):
        pfd_v, ssc_v, msd_v = results[k][0], results[k][1], results[k][2]
        for pv, sv, mv in zip(pfd_v, ssc_v, msd_v):
            flat_g.append(_harm(pv, sv, mv, 1.0, 1.0, 1.0))

    meta = {"pm": round(pm_,4), "dsp": round(dsp_,4), "floor": round(fl,4),
            "be": round(be,4), "bl": round(bl,4), "profile_class": _deg(be, bl)}
    return round(grad,6), bd, [round(g,6) for g in gs], meta, bleu_bk, chrf_bk, flat_g


# ── Statistics ────────────────────────────────────────────────────────────────

def _rank_dict(scores):
    return {s: i+1 for i, s in enumerate(sorted(scores, key=scores.get, reverse=True))}

def _spearman(x, y):
    n = len(x)
    if n < 2: return 0.0, 1.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    d2 = float(np.sum((rx-ry)**2))
    rho = 1.0-6.0*d2/(n*(n**2-1))
    if abs(rho) >= 1.0-EPS: return rho, 0.0
    t = rho*math.sqrt(n-2)/math.sqrt(1-rho**2)
    p = 2*(1-_ncdf(abs(t))) if n>10 else float("nan")
    return rho, p

def _kendall(ra, rb):
    sys = list(ra.keys()); conc=disc=0; n=len(sys)
    for i in range(n):
        for j in range(i+1,n):
            sa=ra[sys[i]]-ra[sys[j]]; sb=rb[sys[i]]-rb[sys[j]]
            if sa*sb>0: conc+=1
            elif sa*sb<0: disc+=1
    tot=n*(n-1)//2
    return (conc-disc)/tot if tot>0 else 0.0

def _ncdf(x): return 0.5*(1+math.erf(x/math.sqrt(2)))

def _sig(p):
    if p!=p: return "   "
    if p<0.001: return "***"
    if p<0.01:  return "** "
    if p<0.05:  return "*  "
    return "   "

def _boot_diff(a, b, n_boot=N_BOOT, seed=42):
    a=np.array(a,float); b=np.array(b,float); n=len(a)
    obs=float(np.mean(a)-np.mean(b))
    rng=np.random.default_rng(seed)
    mu=(np.mean(a)+np.mean(b))/2
    a0=a-np.mean(a)+mu; b0=b-np.mean(b)+mu
    cnt=0; diffs=[]
    for _ in range(n_boot):
        idx=rng.integers(0,n,size=n)
        da=float(np.mean(a0[idx])-np.mean(b0[idx]))
        diffs.append(da)
        if abs(da)>=abs(obs): cnt+=1
    return obs, cnt/n_boot, float(np.percentile(diffs,2.5)), float(np.percentile(diffs,97.5))

def _wilcoxon(a, b):
    diffs=[x-y for x,y in zip(a,b) if x!=y]; n=len(diffs)
    if n<4: return float("nan"), float("nan")
    ad=sorted(enumerate(diffs),key=lambda x:abs(x[1]))
    ranks={i:r+1 for r,(i,_) in enumerate(ad)}
    Wp=sum(ranks[i] for i,d in enumerate(diffs) if d>0)
    Wm=sum(ranks[i] for i,d in enumerate(diffs) if d<0)
    W=min(Wp,Wm); mu=n*(n+1)/4; sig=math.sqrt(n*(n+1)*(2*n+1)/24)
    if sig<EPS: return W, float("nan")
    z=(W-mu)/sig; p=2*(1-_ncdf(abs(z)))
    return W, p


# ── I/O ───────────────────────────────────────────────────────────────────────

def read_bx_tsv(fp):
    rows = []
    with open(fp, encoding="utf-8") as f:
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
        matches=glob.glob(os.path.join(model_dir,f"*_B{b}.tsv"))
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


# ── PMS (inline) ──────────────────────────────────────────────────────────────

def _pms(scores):
    from sklearn.linear_model import LinearRegression
    scores = list(scores)
    s_min, s_max = min(scores), max(scores)
    if abs(s_max-s_min) < 1e-12: return 1.0
    sn = [(s-s_min)/(s_max-s_min) for s in scores]
    n  = len(sn)
    x  = np.array([[i+1] for i in range(n)], float)
    y  = np.array(sn, float)
    reg = LinearRegression().fit(x, y)
    y_hat = reg.predict(x)
    ss_res = float(np.sum((y-y_hat)**2))
    ss_tot = float(np.sum((y-np.mean(y))**2))
    return float(max(0.0, 1.0-ss_res/ss_tot)) if ss_tot>1e-12 else 1.0


# ── Report ────────────────────────────────────────────────────────────────────

SEP  = "─" * 140
SEP2 = "═" * 140

def build_full_report(lang_pair, split, sys_order, grad_scores, bleu_total,
                      chrf_total, bleu_bucket, chrf_bucket, system_results,
                      ssc_adapt_table=None):
    if ssc_adapt_table is None: ssc_adapt_table = SSC_ADAPT_ANALYTIC
    lines=[]; A=lines.append; n=len(sys_order)

    A(SEP2)
    A(f"  GRAD-v3 STATISTICAL ANALYSIS  |  {lang_pair.upper()}  |  {split}  |  {n} systems")
    A(SEP2)

    bleu_r=_rank_dict(bleu_total); chrf_r=_rank_dict(chrf_total); grad_r=_rank_dict(grad_scores)

    A(""); A("  TABLE 1 — SCORE OVERVIEW"); A(SEP)
    A(f"  {'Rk':>3}  {'System':<18}  {'GRAD-v3':>9}  {'PCS':>7}  {'Profile':<11}  "
      f"{'BLEU':>8}  {'chrF':>8}  {'PMS(G)':>8}  {'GRAD_rk':>8}  {'BLEU_rk':>8}  {'chrF_rk':>8}")
    A(f"  {'-'*110}")
    for rk, s in enumerate(sys_order, 1):
        meta = system_results[s][3]
        gs   = system_results[s][2]
        pms_val = _pms(gs)
        A(f"  {rk:>3}  {s:<18}  {grad_scores[s]:>9.6f}  {meta.get('dsp',0.0):>7.4f}  "
          f"{meta.get('profile_class','N/A'):<11}  "
          f"{bleu_total[s]:>8.4f}  {chrf_total[s]:>8.4f}  {pms_val:>8.4f}  "
          f"{grad_r[s]:>8}  {bleu_r[s]:>8}  {chrf_r[s]:>8}")
    A(SEP)
    A("  PMS(G) = Profile Monotonicity Score on per-bucket G-scores (higher = smoother profile)")
    A(SEP)

    bl_head = "  ".join(f"{b:>12}" for b in BUCKET_LABELS)

    A(""); A("  TABLE 2 — BLEU PER BUCKET  (B1-B10)"); A(SEP)
    A(f"  {'System':<18}  {bl_head}  {'Total':>10}")
    A(f"  {'-'*145}")
    for s in sys_order:
        vals="  ".join(f"{bleu_bucket[s][k]:>12.4f}" for k in range(K))
        A(f"  {s:<18}  {vals}  {bleu_total[s]:>10.4f}")
    A(SEP)

    A(""); A("  TABLE 3 — chrF PER BUCKET  (B1-B10)"); A(SEP)
    A(f"  {'System':<18}  {bl_head}  {'Total':>10}")
    A(f"  {'-'*145}")
    for s in sys_order:
        vals="  ".join(f"{chrf_bucket[s][k]:>12.4f}" for k in range(K))
        A(f"  {s:<18}  {vals}  {chrf_total[s]:>10.4f}")
    A(SEP)

    A(""); A("  TABLE 4 — G(c,k) PER BUCKET  (B1-B10)"); A(SEP)
    A(f"  {'System':<18}  {bl_head}  {'GRAD-v3':>10}  {'PMS(G)':>8}")
    A(f"  {'-'*155}")
    for s in sys_order:
        gs=system_results[s][2]
        gs_str="  ".join(f"{gs[k]:>12.4f}" for k in range(K))
        A(f"  {s:<18}  {gs_str}  {grad_scores[s]:>10.6f}  {_pms(gs):>8.4f}")
    A(SEP)

    A(""); A("  TABLE 5 — RANK CORRELATIONS"); A(SEP)
    gv=[grad_scores[s] for s in sys_order]
    bv=[bleu_total[s]  for s in sys_order]
    cv=[chrf_total[s]  for s in sys_order]
    r_gb,p_gb=_spearman(gv,bv); r_gc,p_gc=_spearman(gv,cv); r_bc,p_bc=_spearman(bv,cv)
    t_gb=_kendall(grad_r,bleu_r); t_gc=_kendall(grad_r,chrf_r); t_bc=_kendall(bleu_r,chrf_r)
    A(f"  {'Pair':<26}  {'Spearman ρ':>12}  {'p-value':>10}  {'Sig':>5}  {'Kendall τ':>11}")
    A(f"  {'-'*75}")
    A(f"  {'GRAD-v3 vs BLEU':<26}  {r_gb:>12.4f}  {p_gb:>10.4f}  {_sig(p_gb):>5}  {t_gb:>11.4f}")
    A(f"  {'GRAD-v3 vs chrF':<26}  {r_gc:>12.4f}  {p_gc:>10.4f}  {_sig(p_gc):>5}  {t_gc:>11.4f}")
    A(f"  {'BLEU vs chrF':<26}    {r_bc:>12.4f}  {p_bc:>10.4f}  {_sig(p_bc):>5}  {t_bc:>11.4f}")
    A(SEP)

    A(""); A("  TABLE 6 — BUCKET-LEVEL RANK CORRELATION  (G_k vs BLEU_k / chrF_k)"); A(SEP)
    A(f"  {'Bucket':<14}  {'GRAD vs BLEU_k':>20}  {'GRAD vs chrF_k':>20}")
    A(f"  {'':14}  {'ρ':>12}  {'p':>6}  {'':>4}  {'ρ':>12}  {'p':>6}  {'':>4}")
    A(f"  {'-'*88}")
    for k in range(K):
        Gk=[system_results[s][2][k] for s in sys_order]
        bk=[bleu_bucket[s][k]       for s in sys_order]
        ck=[chrf_bucket[s][k]       for s in sys_order]
        if sum(Gk)<EPS or sum(bk)<EPS:
            A(f"  {BUCKET_LABELS[k]:<14}  {'N/A':>12}  {'':>6}  {'':>4}  {'N/A':>12}  {'':>6}  {'':>4}")
            continue
        r1,p1=_spearman(Gk,bk); r2,p2=_spearman(Gk,ck)
        A(f"  {BUCKET_LABELS[k]:<14}  {r1:>12.4f}  {p1:>6.3f}  {_sig(p1):>4}  {r2:>12.4f}  {p2:>6.3f}  {_sig(p2):>4}")
    A(SEP)

    A(""); A("  TABLE 7 — PAIRWISE SIGNIFICANCE TESTS  (bootstrap + Wilcoxon)"); A(SEP)
    A(f"  {'A vs B':<36}  {'Δ':>8}  {'Boot p':>8}  {'Sig':>4}  {'W':>8}  {'Wilcox p':>9}  {'Sig':>4}")
    A(f"  {'-'*90}")
    flat_g = {s: system_results[s][6] for s in sys_order}
    for i, sa in enumerate(sys_order):
        for sb in sys_order[i+1:]:
            a_=flat_g[sa]; b_=flat_g[sb]; mn=min(len(a_),len(b_))
            if mn<4: continue
            a_=a_[:mn]; b_=b_[:mn]
            obs,bp,_,_=_boot_diff(a_,b_); W,wp=_wilcoxon(a_,b_)
            Wstr  = f"{W:.1f}"  if W  == W  else "N/A"
            wpstr = f"{wp:.4f}" if wp == wp else "N/A"
            A(f"  {sa+' vs '+sb:<36}  {obs:>+8.4f}  {bp:>8.4f}  {_sig(bp):>4}  "
              f"{Wstr:>8}  {wpstr:>9}  {_sig(wp):>4}")
    A(SEP)

    A(""); A("  TABLE 8 — SUMMARY STATISTICS"); A(SEP)
    A(f"  {'Metric':<12}  {'Mean':>8}  {'Std':>8}  {'Min':>8}  {'Median':>8}  {'Max':>8}  {'IQR':>8}  {'CV%':>8}")
    A(f"  {'-'*80}")
    for label, vals in [("GRAD-v3", gv), ("BLEU", bv), ("chrF", cv)]:
        arr=np.array(vals); q25,q75=float(np.percentile(arr,25)),float(np.percentile(arr,75))
        cv_=float(np.std(arr)/np.mean(arr)*100) if np.mean(arr)>EPS else 0.0
        A(f"  {label:<12}  {float(np.mean(arr)):>8.4f}  {float(np.std(arr)):>8.4f}  "
          f"{float(np.min(arr)):>8.4f}  {float(np.median(arr)):>8.4f}  "
          f"{float(np.max(arr)):>8.4f}  {q75-q25:>8.4f}  {cv_:>7.1f}%")
    A(SEP)

    A(""); A(SEP2); A("  NOTES"); A(SEP2)
    A("""
  BLEU: sentence-smoothed (Chen & Cherry 2014, max_n=4).
  chrF: character n-gram F-score (β=2, max_n=6).
  Bootstrap: paired, 2000 resamples, two-tailed.
  Wilcoxon: signed-rank, normal approximation.
  B1-B10: 10-token ranges (1-10, 11-20, ..., 91+).
  PCS: exp(-γ|β_early|) × exp(-γ|β_late|) — bidirectional profile penalty.
  PMS(G): Profile Monotonicity Score on G-score bucket profile (R² of OLS fit).
  Final system judgment is based on PMS — see *_pms.txt.
""")
    A(SEP2)
    return "\n".join(lines)


def main():
    pa = argparse.ArgumentParser(description="GRAD-v3 stats — batched B1-B10")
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
        print(f"\n{'='*60}\n  Stats  |  {lp}  |  {sp}  |  {len(models)} models\n{'='*60}")
        ssc_tbl = get_ssc_adapt(lp)
        n_w = args.workers or mp.cpu_count()

        system_res = {}; bleu_total = {}; chrf_total = {}
        bleu_bk_all = {}; chrf_bk_all = {}

        for nm, md in models:
            print(f"  Computing {nm} ({n_w} workers) ...", end=" ", flush=True)
            bl = load_model_buckets(md, nm)
            grad, bd, gs, meta, bleu_bk, chrf_bk, flat_g = compute_grad_batched(bl, ssc_tbl, n_w)
            system_res[nm] = (grad, bd, gs, meta, bleu_bk, chrf_bk, flat_g)
            all_pairs_bleu = [v for v in bleu_bk if v > 0]
            all_pairs_chrf = [v for v in chrf_bk if v > 0]
            bleu_total[nm]      = float(np.mean(bleu_bk)) if bleu_bk else 0.0
            chrf_total[nm]      = float(np.mean(chrf_bk)) if chrf_bk else 0.0
            bleu_bk_all[nm]     = bleu_bk
            chrf_bk_all[nm]     = chrf_bk
            print(f"GRAD={grad:.4f}  BLEU={bleu_total[nm]:.4f}  chrF={chrf_total[nm]:.4f}")

        sys_order = sorted(system_res, key=lambda s: system_res[s][0], reverse=True)
        report = build_full_report(
            lp, sp, sys_order,
            {s: system_res[s][0] for s in sys_order},
            bleu_total, chrf_total, bleu_bk_all, chrf_bk_all,
            system_res, ssc_adapt_table=ssc_tbl)

        out_path = os.path.join(args.out_dir, f"{lp}_{sp}_stats.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  Stats report → {out_path}")

    print("\n  Done.\n")

if __name__ == "__main__":
    main()
