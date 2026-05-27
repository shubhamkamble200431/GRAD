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


def tokenize(t):
    return [x for x in t.strip().split() if x]

def char_list(t):
    return list(unicodedata.normalize("NFC", t.strip()))


_PW = [1.0, 0.75, 0.5, 0.25]

def pfd(hyp, ref):
    n = len(ref)
    if n == 0:
        return 0.0
    hb = defaultdict(int)
    for t in hyp:
        hb[t] += 1
    num = den = 0.0
    for q, w in enumerate(_PW):
        s = ref[(q * n) // 4 : ((q + 1) * n) // 4 if q < 3 else n]
        if not s:
            continue
        sb = defaultdict(int)
        for t in s:
            sb[t] += 1
        num += w * sum(min(sb[t], hb[t]) for t in sb) / len(s)
        den += w
    return num / den if den else 0.0


def ngset(tok, n):
    return (set(tuple(tok[i : i + n]) for i in range(len(tok) - n + 1))
            if len(tok) >= n else set())

def ssc(hyp, ref, bidx):
    n   = {0: 3, 1: 3, 2: 2, 3: 1, 4: 1}[bidx]
    L   = len(ref)
    if L == 0:
        return 0.0
    segs = [ref[: L // 3], ref[L // 3 : 2 * L // 3], ref[2 * L // 3 :]]
    hng  = ngset(hyp, n)
    covs = []
    for seg in segs:
        sng = ngset(seg, n)
        if sng:
            covs.append(len(sng & hng) / len(sng))
        elif seg:
            covs.append(len(set(seg) & set(hyp)) / len(set(seg)))
        else:
            covs.append(0.0)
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
    if not r:
        return 0.0
    return max(0.0, 1.0 - lev(char_list(hyp_r), r) / len(r))


def weights(pl, sl, ml):
    if len(pl) < MIN_STABLE:
        return 1.0, 1.0, 1.0
    def sd(v):
        return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    sds = [sd(pl), sd(sl), sd(ml)]
    tot = sum(sds)
    if tot < EPS:
        return 1.0, 1.0, 1.0
    return 3 * sds[0] / tot, 3 * sds[1] / tot, 3 * sds[2] / tot


def harm(p, s, m, w1, w2, w3):
    d = w1 / (p + EPS) + w2 / (s + EPS) + w3 / (m + EPS)
    return float(min(1.0, max(0.0, 3.0 / d)))


def dsp(G):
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


def read_bx_tsv(fp):
    rows = []
    with open(fp, encoding="utf-8") as f:
        first_line = f.readline()
        f.seek(0)
        sep = "\t" if first_line.count("\t") >= first_line.count(",") else ","
        reader = csv.reader(f, delimiter=sep)
        header = None
        col_ref  = None
        col_hyp  = None
        col_slen = None
        for lnum, parts in enumerate(reader):
            parts = [p.strip() for p in parts]
            if lnum == 0:
                lower = [h.lower() for h in parts]
                try:
                    col_ref  = lower.index("ref")
                    col_hyp  = lower.index("hyp")
                    col_slen = lower.index("src_len")
                    header   = parts
                    continue
                except ValueError:
                    try:
                        int(parts[0])
                        col_slen, col_ref, col_hyp = 0, 1, 2
                    except (ValueError, IndexError):
                        continue
            if len(parts) <= max(col_ref, col_hyp, col_slen):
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
        matches  = glob.glob(os.path.join(model_dir, f"*_B{b}.tsv"))
        matches += glob.glob(os.path.join(model_dir, f"*_b{b}.tsv"))
        if not matches:
            exact = os.path.join(model_dir, f"{model_name}_B{b}.tsv")
            matches = [exact] if os.path.exists(exact) else []
        if not matches:
            print(f"  [warn] Missing B{b} file in {model_dir}")
            buckets.append([])
        else:
            rows = read_bx_tsv(matches[0])
            print(f"    B{b}: {len(rows)} rows  ({os.path.basename(matches[0])})")
            buckets.append(rows)
    return buckets


def compute_grad(bucket_lists, ssc_adapt_table=None):
    if ssc_adapt_table is None:
        ssc_adapt_table = SSC_ADAPT_ANALYTIC

    bd = []
    gs = []
    for k, pairs in enumerate(bucket_lists):
        if not pairs:
            bd.append({"n": 0, "pfd": 0.0, "ssc": 0.0, "msd": 0.0,
                       "w1": 1.0, "w2": 1.0, "w3": 1.0, "G": 0.0})
            gs.append(0.0)
            continue

        pl = [pfd(tokenize(h), tokenize(r)) for _, h, r in pairs]
        sl_ = [min(1.0, ssc(tokenize(h), tokenize(r), k) * ssc_adapt_table[k])
               for _, h, r in pairs]
        ml  = [msd(h, r) for _, h, r in pairs]

        w1, w2, w3 = weights(pl, sl_, ml)
        pv = float(np.mean(pl))
        sv = float(np.mean(sl_))
        mv = float(np.mean(ml))
        g  = harm(pv, sv, mv, w1, w2, w3)

        bd.append({
            "n":   len(pairs),
            "pfd": round(pv, 4),
            "ssc": round(sv, 4),
            "msd": round(mv, 4),
            "w1":  round(w1, 4),
            "w2":  round(w2, 4),
            "w3":  round(w3, 4),
            "G":   round(g, 6),
        })
        gs.append(g)

    active = [g for g, b in zip(gs, bd) if b["n"] > 0]
    if not active:
        return {"GRAD": 0.0, "power_mean": 0.0, "dsp_val": 0.0, "floor": 0.0,
                "beta_early": 0.0, "beta_late": 0.0, "lsi": 0.0,
                "profile_class": "N/A",
                "bucket_details": bd,
                "g_scores": [round(g, 6) for g in gs],
                "n_total": 0}

    pm_      = float((np.mean([v ** POWER_P for v in active])) ** (1 / POWER_P))
    dsp_, be, bl = dsp(gs)
    fl       = max(
        float(min(g for g, b in zip(gs, bd)
                  if b["n"] >= max(1, MIN_STABLE // 4))),
        EPS_FLOOR)
    grad     = (pm_ * dsp_ * fl) ** (1 / 3)

    active_pairs = [(g, b) for g, b in zip(gs, bd) if b["n"] > 0]
    if len(active_pairs) >= 2:
        g_first = active_pairs[0][0]
        g_last  = active_pairs[-1][0]
        lsi_val = (g_last - g_first) / max(abs(g_last), abs(g_first), EPS)
    else:
        lsi_val = 0.0

    return {
        "GRAD":          round(grad, 6),
        "power_mean":    round(pm_,  4),
        "dsp_val":       round(dsp_, 4),
        "floor":         round(fl,   4),
        "beta_early":    round(be,   4),
        "beta_late":     round(bl,   4),
        "lsi":           round(lsi_val, 4),
        "profile_class": deg_class(be, bl),
        "bucket_details": bd,
        "g_scores":      [round(g, 6) for g in gs],
        "n_total":       sum(b["n"] for b in bd),
    }


SEP  = "─" * 132
SEP2 = "═" * 132

def format_report(lang_pair, split, ranked):
    lines = []
    A = lines.append

    A(SEP2)
    A(f"  GRAD-v3 RESULTS  |  Lang-pair: {lang_pair.upper()}  |"
      f"  Split: {split}  |  Systems: {len(ranked)}")
    A(SEP2)

    A("")
    A("  TABLE 1 — GRAD-v3 RANKING SUMMARY")
    A(SEP)
    gs_head = "  ".join(f"{b:>9}" for b in BUCKET_SHORT)
    A(f"  {'Rk':>3}  {'System':<18}  {'N':>6}  "
      f"{'GRAD-v3':>9}  {'PM':>7}  {'PCS':>7}  {'Floor':>7}  "
      f"{'β_early':>8}  {'β_late':>7}  {'LSI':>7}  {gs_head}  Profile")
    A(f"  {'-'*138}")
    for rk, (nm, res) in enumerate(ranked, 1):
        gs_str = "  ".join(f"{res['g_scores'][k]:>9.4f}" for k in range(K))
        A(f"  {rk:>3}  {nm:<18}  {res['n_total']:>6}  "
          f"{res['GRAD']:>9.6f}  {res['power_mean']:>7.4f}  "
          f"{res['dsp_val']:>7.4f}  {res['floor']:>7.4f}  "
          f"{res['beta_early']:>8.4f}  {res['beta_late']:>7.4f}  "
          f"{res['lsi']:>7.4f}  "
          f"{gs_str}  {res['profile_class']}")
    A(SEP)

    A("")
    A("  TABLE 2 — PER-SYSTEM BUCKET BREAKDOWN  (PFD / SSC_adapted / MSD  per bucket)")
    for rk, (nm, res) in enumerate(ranked, 1):
        A("")
        A(SEP2)
        A(f"  RANK #{rk}  |  {nm}  |  N={res['n_total']}  |  "
          f"GRAD-v3={res['GRAD']:.6f}  "
          f"[PM={res['power_mean']:.4f} × PCS={res['dsp_val']:.4f}"
          f" × Floor={res['floor']:.4f}]^(1/3)")
        A(f"  β_early={res['beta_early']:+.4f}   β_late={res['beta_late']:+.4f}"
          f"   LSI={res['lsi']:+.4f}   Profile: {res['profile_class']}")
        A(SEP)
        A(f"  {'Bucket':<14}  {'N':>5}  {'PFD':>7}  {'SSC*':>7}  {'MSD':>7}  "
          f"{'w_PFD':>6}  {'w_SSC':>6}  {'w_MSD':>6}  {'G(c,k)':>9}")
        A(f"  {'-'*87}")
        for k, b in enumerate(res["bucket_details"]):
            fm = "  ◄ floor" if b["n"] > 0 and abs(b["G"] - res["floor"]) < 1e-9 else ""
            A(f"  {BUCKET_LABELS[k]:<14}  {b['n']:>5}  "
              f"{b['pfd']:>7.4f}  {b['ssc']:>7.4f}  {b['msd']:>7.4f}  "
              f"{b['w1']:>6.4f}  {b['w2']:>6.4f}  {b['w3']:>6.4f}  "
              f"{b['G']:>9.6f}{fm}")
        A(f"  (* SSC already scaled by Fix-1 adaptive factor: "
          f"B1-B2×1.0, B3×1.5, B4-B5×2.5)")

    A("")
    A(SEP2)
    A("  TABLE 3 — COMPONENT SCORE MATRIX  (per-system per-bucket means)")
    A(SEP2)
    bl_head = "  ".join(f"{b:>10}" for b in BUCKET_LABELS)
    for comp_key, comp_label in [("pfd", "PFD"), ("ssc", "SSC (adapted)"), ("msd", "MSD")]:
        A(f"\n  {comp_label}")
        A(f"  {'System':<18}  {bl_head}")
        A(f"  {'-'*95}")
        for _, (nm, res) in enumerate(ranked, 1):
            vals = "  ".join(
                f"{res['bucket_details'][k][comp_key]:>10.4f}" for k in range(K))
            A(f"  {nm:<18}  {vals}")

    A("")
    A(SEP2)
    A("  TABLE 4 — G(c,k) MATRIX  (per-system per-bucket harmonic mean score)")
    A(SEP)
    A(f"  {'System':<18}  {bl_head}  {'GRAD-v3':>10}")
    A(f"  {'-'*100}")
    for _, (nm, res) in enumerate(ranked, 1):
        gs_str = "  ".join(
            f"{res['g_scores'][k]:>10.4f}" for k in range(K))
        A(f"  {nm:<18}  {gs_str}  {res['GRAD']:>10.6f}")
    A(SEP)

    A("")
    A(SEP2)
    A("  GRAD-v3 formula:  (PowerMean_p=2  ×  PCS  ×  Floor)^(1/3)")
    A("  Fix-1: adaptive SSC n-gram (n=3 B1-B2, n=2 B3, n=1 B4-B5)")
    A("  Fix-2: DSP slope normalised by bucket mean (relative)")
    A("  Fix-3: cube-root scaling (spreads distribution, preserves rankings)")
    A("  Fix-4: LP-aware SSC scale (×2.5 for morphologically complex targets only)")
    A("  Fix-5: PCS (bidirectional) — penalises BOTH degrading AND improving profiles")
    A("  LSI  : Length Sensitivity Index = (G_last − G_first)/max(|G_last|,|G_first|)")
    A("         LSI > 0 → IMPROVING (short sentences harder; zero-shot domain effect)")
    A("         LSI < 0 → DEGRADING (long sentences harder; deployment risk)")
    A("         LSI ≈ 0 → FLAT (consistent quality across sentence lengths)")
    A(SEP2)

    return "\n".join(lines)


def discover_models(root, lang_pair_filter=None, split_filter=None):
    entries = []
    for lp in sorted(os.listdir(root)):
        if lang_pair_filter and lp != lang_pair_filter:
            continue
        lp_path = os.path.join(root, lp)
        if not os.path.isdir(lp_path):
            continue
        for sp in sorted(os.listdir(lp_path)):
            if split_filter and sp != split_filter:
                continue
            sp_path = os.path.join(lp_path, sp)
            if not os.path.isdir(sp_path):
                continue
            for model in sorted(os.listdir(sp_path)):
                model_path = os.path.join(sp_path, model)
                if not os.path.isdir(model_path):
                    continue
                if glob.glob(os.path.join(model_path, "*_B?.tsv")):
                    entries.append((lp, sp, model, model_path))
    return entries


def main():
    pa = argparse.ArgumentParser(
        description="GRAD-v3 from B1-B5 TSV files (id/bucket/role/src/ref/hyp/src_len)")
    pa.add_argument("--root",       "-r", default=None,
                    help="Root results directory (auto-discovers lang-pair/split/model)")
    pa.add_argument("--model-dirs", "-m", nargs="+", default=None,
                    help="Explicit list of model directories (bypasses discovery)")
    pa.add_argument("--lang-pair",  default="unknown",
                    help="Lang-pair label, e.g. en-hi")
    pa.add_argument("--split",      default="zeroshot",
                    help="Split label, e.g. zeroshot")
    pa.add_argument("--out-dir",    "-o", default="./grad_results",
                    help="Output directory for .txt reports")
    args = pa.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.model_dirs:
        entries = [(args.lang_pair, args.split,
                    os.path.basename(d.rstrip("/\\")), d)
                   for d in args.model_dirs]
    elif args.root:
        entries = discover_models(args.root, args.lang_pair
                                  if args.lang_pair != "unknown" else None,
                                  args.split
                                  if args.split != "zeroshot" else None)
        if not entries:
            entries = discover_models(args.root,
                                      args.lang_pair
                                      if args.lang_pair != "unknown" else None)
    else:
        pa.error("Provide --root or --model-dirs")

    if not entries:
        sys.exit("ERROR: No model directories with *_B?.tsv files found.")

    groups = defaultdict(list)
    for lp, sp, nm, md in entries:
        groups[(lp, sp)].append((nm, md))

    for (lp, sp), models in sorted(groups.items()):
        print(f"\n{'='*70}")
        print(f"  Lang-pair: {lp}  |  Split: {sp}  |  Models: {len(models)}")
        print(f"{'='*70}")

        ssc_tbl = get_ssc_adapt(lp)
        print(f"  SSC scale: {'COMPLEX (×2.5 at B4-B5)' if ssc_tbl is SSC_ADAPT_COMPLEX else 'ANALYTIC (×1.0 all buckets)'}")

        ranked = []
        for nm, md in models:
            print(f"\n  [{nm}]")
            buckets = load_model_buckets(md, nm)
            res     = compute_grad(buckets, ssc_tbl)
            ranked.append((nm, res))
            print(f"  → GRAD-v3={res['GRAD']:.6f}  N={res['n_total']}"
                  f"  LSI={res['lsi']:+.4f}  Profile={res['profile_class']}")

        ranked.sort(key=lambda x: x[1]["GRAD"], reverse=True)
        report = format_report(lp, sp, ranked)

        out_name = f"{lp}_{sp}_grad_scores.txt"
        out_path = os.path.join(args.out_dir, out_name)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n  Report saved → {out_path}")

    print("\n  Done.\n")


if __name__ == "__main__":
    main()
