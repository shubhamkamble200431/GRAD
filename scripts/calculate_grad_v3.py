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

def get_ssc_adapt(lang_pair):
    lp = str(lang_pair).lower().replace("/", "-")
    return SSC_ADAPT_COMPLEX if lp in COMPLEX_TARGET_PAIRS else SSC_ADAPT_ANALYTIC


# ── Sentence-level metrics (top-level for pickling) ───────────────────────────

def _tokenize(t):
    return [x for x in t.strip().split() if x]

def _char_list(t):
    return list(unicodedata.normalize("NFC", t.strip()))

_PW = [1.0, 0.75, 0.5, 0.25]

def _pfd(hyp, ref):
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

def _ngset(tok, n):
    return (set(tuple(tok[i : i + n]) for i in range(len(tok) - n + 1))
            if len(tok) >= n else set())

def _ssc(hyp, ref, bidx):
    n = SSC_N_MAP.get(bidx, 1); L = len(ref)
    if L == 0: return 0.0
    segs = [ref[:L//3], ref[L//3:2*L//3], ref[2*L//3:]]
    hng  = _ngset(hyp, n)
    covs = []
    for seg in segs:
        sng = _ngset(seg, n)
        if sng:   covs.append(len(sng & hng) / len(sng))
        elif seg: covs.append(len(set(seg) & set(hyp)) / len(set(seg)))
        else:     covs.append(0.0)
    return float(np.mean(covs))

def _lev(a, b):
    m, n = len(a), len(b)
    if m == 0: return n
    if n == 0: return m
    p = list(range(n + 1))
    for i in range(1, m + 1):
        c = [i] + [0] * n
        for j in range(1, n + 1):
            c[j] = min(p[j]+1, c[j-1]+1, p[j-1]+(0 if a[i-1]==b[j-1] else 1))
        p = c
    return p[n]

def _msd(hyp_r, ref_r):
    r = _char_list(ref_r)
    if not r: return 0.0
    return max(0.0, 1.0 - _lev(_char_list(hyp_r), r) / len(r))


# ── Batched bucket worker (runs in subprocess) ────────────────────────────────

def _bucket_worker(args):
    """Process one (bucket_idx, pairs, ssc_adapt_table) chunk."""
    k, pairs, ssc_adapt_table = args
    if not pairs:
        return k, np.array([]), np.array([]), np.array([])

    hyp_toks = [_tokenize(h) for _, h, r in pairs]
    ref_toks  = [_tokenize(r) for _, h, r in pairs]
    hyps      = [h for _, h, _ in pairs]
    refs      = [r for _, _, r in pairs]
    scale     = ssc_adapt_table[k]

    pfd_v  = np.array([_pfd(ht, rt)         for ht, rt in zip(hyp_toks, ref_toks)], dtype=float)
    ssc_v  = np.array([min(1.0, _ssc(ht, rt, k) * scale) for ht, rt in zip(hyp_toks, ref_toks)], dtype=float)
    msd_v  = np.array([_msd(h, r)           for h,  r  in zip(hyps,      refs)],     dtype=float)
    return k, pfd_v, ssc_v, msd_v


def _weights(pl, sl, ml):
    if len(pl) < MIN_STABLE: return 1.0, 1.0, 1.0
    def sd(v): return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    sds = [sd(pl), sd(sl), sd(ml)]; tot = sum(sds)
    if tot < EPS: return 1.0, 1.0, 1.0
    return 3*sds[0]/tot, 3*sds[1]/tot, 3*sds[2]/tot

def _harm(p, s, m, w1, w2, w3):
    d = w1/(p+EPS) + w2/(s+EPS) + w3/(m+EPS)
    return float(min(1.0, max(0.0, 3.0/d)))

def _dsp_pcs(G):
    be_r = float(np.polyfit([1,2,3,4,5,6], G[:6], 1)[0])
    bl_r = float(np.polyfit([5,6,7,8,9,10], G[4:], 1)[0])
    be = float(np.clip(be_r / (float(np.mean(G[:6])) + EPS), -1, 1))
    bl = float(np.clip(bl_r / (float(np.mean(G[4:])) + EPS), -1, 1))
    pcs = math.exp(-GAMMA * abs(be)) * math.exp(-GAMMA * abs(bl))
    return pcs, be, bl

def _deg_class(be, bl):
    if   be < -0.05 and bl < -0.02: return "MONOTONE"
    elif be < -0.05:                 return "EARLY"
    elif bl < -0.02:                 return "LATE"
    elif be > 0.05 or bl > 0.02:    return "IMPROVING"
    else:                            return "FLAT"


def _bucket_worker(args):
    k, pairs, ssc_adapt_table = args
    if not pairs:
        return k, np.array([]), np.array([]), np.array([])
    hyp_toks = [_tokenize(h) for _, h, r in pairs]
    ref_toks  = [_tokenize(r) for _, h, r in pairs]
    hyps      = [h for _, h, _ in pairs]
    refs      = [r for _, _, r in pairs]
    scale     = ssc_adapt_table[k]
    pfd_v = np.array([_pfd(ht, rt)                              for ht, rt in zip(hyp_toks, ref_toks)], dtype=float)
    ssc_v = np.array([min(1.0, _ssc(ht, rt, k) * scale)       for ht, rt in zip(hyp_toks, ref_toks)], dtype=float)
    msd_v = np.array([_msd(h, r)                               for h,  r  in zip(hyps,      refs)],    dtype=float)
    return k, pfd_v, ssc_v, msd_v


def compute_grad(bucket_lists, ssc_adapt_table=None, n_workers=None):
    if ssc_adapt_table is None:
        ssc_adapt_table = SSC_ADAPT_ANALYTIC
    if n_workers is None:
        n_workers = min(mp.cpu_count(), K)

    work = [(k, bucket_lists[k], ssc_adapt_table) for k in range(K)]
    results = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for fut in as_completed({ex.submit(_bucket_worker, w): w[0] for w in work}):
            k, pfd_v, ssc_v, msd_v = fut.result()
            results[k] = (pfd_v, ssc_v, msd_v)

    bd = []; gs = []
    for k in range(K):
        pfd_v, ssc_v, msd_v = results[k]
        n = len(pfd_v)
        if n == 0:
            bd.append({"n": 0, "pfd": 0.0, "ssc": 0.0, "msd": 0.0,
                       "w1": 1.0, "w2": 1.0, "w3": 1.0, "G": 0.0})
            gs.append(0.0); continue
        w1, w2, w3 = _weights(pfd_v.tolist(), ssc_v.tolist(), msd_v.tolist())
        pv = float(pfd_v.mean()); sv = float(ssc_v.mean()); mv = float(msd_v.mean())
        g  = _harm(pv, sv, mv, w1, w2, w3)
        bd.append({"n": n, "pfd": round(pv,4), "ssc": round(sv,4), "msd": round(mv,4),
                   "w1": round(w1,4), "w2": round(w2,4), "w3": round(w3,4), "G": round(g,6)})
        gs.append(g)

    active = [g for g, b in zip(gs, bd) if b["n"] > 0]
    if not active:
        return {"GRAD": 0.0, "power_mean": 0.0, "dsp_val": 0.0, "floor": 0.0,
                "beta_early": 0.0, "beta_late": 0.0,
                "profile_class": "N/A", "bucket_details": bd,
                "g_scores": [round(g,6) for g in gs], "n_total": 0}

    pm_      = float((np.mean([v**POWER_P for v in active]))**(1/POWER_P))
    dsp_, be, bl = _dsp_pcs(gs)
    fl       = max(float(min(g for g, b in zip(gs, bd)
                             if b["n"] >= max(1, MIN_STABLE//4))), EPS_FLOOR)
    grad     = (pm_ * dsp_ * fl)**(1/3)

    return {
        "GRAD":          round(grad, 6),
        "power_mean":    round(pm_,  4),
        "dsp_val":       round(dsp_, 4),
        "floor":         round(fl,   4),
        "beta_early":    round(be,   4),
        "beta_late":     round(bl,   4),
        "profile_class": _deg_class(be, bl),
        "bucket_details": bd,
        "g_scores":      [round(g, 6) for g in gs],
        "n_total":       sum(b["n"] for b in bd),
    }


# ── I/O ───────────────────────────────────────────────────────────────────────

def read_bx_tsv(fp):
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
                    try: int(parts[0]); col_slen, col_ref, col_hyp = 0, 1, 2
                    except (ValueError, IndexError): continue
            if col_ref is None or len(parts) <= max(col_ref, col_hyp, col_slen): continue
            try: sl = int(parts[col_slen])
            except ValueError: continue
            rows.append((sl, parts[col_hyp], parts[col_ref]))
    return rows

def load_model_buckets(model_dir, model_name):
    buckets = []
    for b in range(1, K + 1):
        matches  = glob.glob(os.path.join(model_dir, f"*_B{b}.tsv"))
        matches += glob.glob(os.path.join(model_dir, f"*_b{b}.tsv"))
        if not matches:
            exact = os.path.join(model_dir, f"{model_name}_B{b}.tsv")
            matches = [exact] if os.path.exists(exact) else []
        if not matches:
            print(f"  [warn] Missing B{b} in {model_dir}")
            buckets.append([])
        else:
            rows = read_bx_tsv(matches[0])
            print(f"    B{b}: {len(rows):,} rows")
            buckets.append(rows)
    return buckets

def discover_models(root, lp_filter=None, sp_filter=None):
    entries = []
    for lp in sorted(os.listdir(root)):
        if lp_filter and lp != lp_filter: continue
        lp_path = os.path.join(root, lp)
        if not os.path.isdir(lp_path): continue
        for sp in sorted(os.listdir(lp_path)):
            if sp_filter and sp != sp_filter: continue
            sp_path = os.path.join(lp_path, sp)
            if not os.path.isdir(sp_path): continue
            for model in sorted(os.listdir(sp_path)):
                mp_ = os.path.join(sp_path, model)
                if not os.path.isdir(mp_): continue
                has = (glob.glob(os.path.join(mp_, "*_B?.tsv")) or
                       glob.glob(os.path.join(mp_, "*_B??.tsv")))
                if has: entries.append((lp, sp, model, mp_))
    return entries


# ── Report ────────────────────────────────────────────────────────────────────

SEP  = "─" * 140
SEP2 = "═" * 140

def format_report(lang_pair, split, ranked):
    lines = []; A = lines.append
    A(SEP2)
    A(f"  GRAD-v3 RESULTS  |  Lang-pair: {lang_pair.upper()}  |  Split: {split}  |  Systems: {len(ranked)}")
    A(SEP2)

    A(""); A("  TABLE 1 — GRAD-v3 RANKING SUMMARY"); A(SEP)
    gs_head = "  ".join(f"{b:>9}" for b in BUCKET_SHORT)
    A(f"  {'Rk':>3}  {'System':<18}  {'N':>6}  {'GRAD-v3':>9}  {'PM':>7}  "
      f"{'PCS':>7}  {'Floor':>7}  {'β_early':>8}  {'β_late':>7}  {gs_head}  Profile")
    A(f"  {'-'*160}")
    for rk, (nm, res) in enumerate(ranked, 1):
        gs_str = "  ".join(f"{res['g_scores'][k]:>9.4f}" for k in range(K))
        A(f"  {rk:>3}  {nm:<18}  {res['n_total']:>6}  {res['GRAD']:>9.6f}  "
          f"{res['power_mean']:>7.4f}  {res['dsp_val']:>7.4f}  {res['floor']:>7.4f}  "
          f"{res['beta_early']:>8.4f}  {res['beta_late']:>7.4f}  {gs_str}  {res['profile_class']}")
    A(SEP)

    A(""); A("  TABLE 2 — PER-SYSTEM BUCKET BREAKDOWN"); A(SEP)
    for rk, (nm, res) in enumerate(ranked, 1):
        A(f"\n  RANK #{rk}  {nm}  N={res['n_total']}  GRAD={res['GRAD']:.6f}")
        A(f"  {'Bucket':<14}  {'N':>5}  {'PFD':>7}  {'SSC*':>7}  {'MSD':>7}  "
          f"{'w_PFD':>6}  {'w_SSC':>6}  {'w_MSD':>6}  {'G(c,k)':>9}")
        A(f"  {'-'*80}")
        for k, b in enumerate(res["bucket_details"]):
            fm = "  ◄ floor" if b["n"] > 0 and abs(b["G"] - res["floor"]) < 1e-9 else ""
            A(f"  {BUCKET_LABELS[k]:<14}  {b['n']:>5}  {b['pfd']:>7.4f}  "
              f"{b['ssc']:>7.4f}  {b['msd']:>7.4f}  {b['w1']:>6.4f}  "
              f"{b['w2']:>6.4f}  {b['w3']:>6.4f}  {b['G']:>9.6f}{fm}")

    A(""); A(SEP2)
    A("  TABLE 3 — G(c,k) MATRIX"); A(SEP)
    bl_head = "  ".join(f"{b:>12}" for b in BUCKET_LABELS)
    A(f"  {'System':<18}  {bl_head}  {'GRAD-v3':>10}")
    A(f"  {'-'*145}")
    for _, (nm, res) in enumerate(ranked, 1):
        gs_str = "  ".join(f"{res['g_scores'][k]:>12.4f}" for k in range(K))
        A(f"  {nm:<18}  {gs_str}  {res['GRAD']:>10.6f}")
    A(SEP)

    A(""); A(SEP2)
    A("  GRAD-v3 = (PM_p2 × PCS × Floor)^(1/3)")
    A("  B1-B10 (10-token ranges)  |  Early slope B1-B5  |  Late slope B6-B10")
    A(SEP2)
    return "\n".join(lines)


def main():
    pa = argparse.ArgumentParser(description="GRAD-v3 — batched B1-B10")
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
        print(f"\n{'='*60}\n  {lp}  |  {sp}  |  {len(models)} models\n{'='*60}")
        ssc_tbl = get_ssc_adapt(lp)
        ranked  = []
        for nm, md in models:
            print(f"\n  [{nm}]")
            buckets = load_model_buckets(md, nm)
            res     = compute_grad(buckets, ssc_tbl, args.workers)
            ranked.append((nm, res))
            print(f"  → GRAD={res['GRAD']:.6f}  N={res['n_total']}  Profile={res['profile_class']}")

        ranked.sort(key=lambda x: x[1]["GRAD"], reverse=True)
        report   = format_report(lp, sp, ranked)
        out_path = os.path.join(args.out_dir, f"{lp}_{sp}_grad_scores.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  Report → {out_path}")

    print("\n  Done.\n")

if __name__ == "__main__":
    main()
