"""How the transaction cost changes the portfolio case, and which fee further runs use. Compares portfolio100 (fee 0.1 %),
portfolio100_f05 (0.5 %) and portfolio100_f1 (1 %): fast_sddp, 4 threads, seed 1, 20 minutes, nested CVaR, tag fee_s1,
policy evaluated on the 2,000 common lattice paths (seed 7) with TRADES=1 (harness/run.py). The function trade_stats
also serves harness/run.py (TRADES=1).
Usage: python3 harness/portfolio_fee.py          prints the table and the choice (reads BENCH_RESULTS)
       python3 harness/portfolio_fee.py --choice prints only the chosen case, or "none"
The choice, fixed before the runs:
1. A bound "settles clearly more slowly" than with 0.1 % when its relative change from 1 to 20 minutes and its relative
   change from 10 to 20 minutes are both at least SLOWER times those with 0.1 %.
2. A policy is "degenerate" when it is buy and hold (at least DEGENERATE of the paths trade nothing after stage 0, or the mean
   turnover per stage is below LOW_TURNOVER) or everything in the bank (at least DEGENERATE of the wealth in the bank at
   stage 0, or on average over the paths and stages 0 .. T - 2).
3. 1 % if it settles clearly more slowly and is not degenerate, else 0.5 % under the same conditions, else none.
Definitions, as in the tutorial docs/source/tutorials/portfolio.ipynb, section 8: a stock is traded or held above EPS (in
money, the wealth starts at 100). Turnover at stage t: the value bought and sold over the positions after trading, stages
1 .. T - 2, the stages after the initial purchase that can trade."""
import json
import os
import sys

EPS = 1e-6
SLOWER = 2.0
DEGENERATE = 0.9
LOW_TURNOVER = 0.01
CASES = (("portfolio100", 0.001), ("portfolio100_f05", 0.005), ("portfolio100_f1", 0.01))
TIMES = (10, 60, 300, 600, 1200)


def trade_stats(sim, first_stage, T):
    """What a policy does: the stage-0 decision and, over the paths of the Simulation `sim`, its trades."""
    import numpy as np
    assets = [k[2:] for k in first_stage if k.startswith("x_")]
    x0 = np.array([first_stage["x_" + a] for a in assets])
    bank0 = first_stage["bank"]
    dec = sim.decisions
    bought_sold = np.stack([dec["buy_" + a][:, :T - 1] + dec["sell_" + a][:, :T - 1] for a in assets], axis=2)   # n, T - 1, stocks
    bank = dec["bank"][:, :T - 1]
    total = sum(dec["x_" + a][:, :T - 1] for a in assets) + bank
    later = bought_sold[:, 1:, :]
    held = np.stack([dec["x_" + a][:, :T - 1] for a in assets], axis=2) > EPS
    return {"stocks_held_stage0": int((x0 > EPS).sum()), "largest_weight_stage0": float(x0.max() / (x0.sum() + bank0)),
            "bank_share_stage0": float(bank0 / (x0.sum() + bank0)),
            "largest_stock_stage0": assets[int(x0.argmax())],
            "mean_stocks_traded_per_stage": float((later > EPS).sum(axis=2).mean()),
            "mean_turnover_per_stage": float((later.sum(axis=2) / total[:, 1:]).mean()),
            "share_paths_no_trade_after_stage0": float((later <= EPS).all(axis=(1, 2)).mean()),
            "mean_bank_share": float((bank / total).mean()), "mean_stocks_held": float(held[:, 1:].sum(axis=2).mean()),
            "eps": EPS}


def bound_at(d, sec):
    """The bound of the last summary row at or before sec seconds of training."""
    s = d["summary"]
    rows = [b for b, t in zip(s["bound"], s["seconds"]) if t <= sec]
    return rows[-1] if rows else None


def load(case, results):
    f = os.path.join(results, case, "cvar", "fast_t4_fee_s1.json")
    return json.load(open(f)) if os.path.exists(f) else None


def facts(d):
    b = {t: bound_at(d, t) for t in TIMES}
    last = b[1200]
    return {"bound": b, "change_1_20": abs(b[60] - last) / abs(last) if b[60] and last else None,
            "change_10_20": abs(b[600] - last) / abs(last) if b[600] and last else None, "iterations": d["iterations"],
            "trades": d.get("trades", {}), "sim_mean": d.get("sim_mean"), "sim_se": d.get("sim_se"),
            "maxrss_mb": d.get("maxrss_mb"), "solves": d.get("total_solves"), "seconds": d.get("t_solve")}


def degenerate(t):
    """Why the policy is degenerate, or "" (it is not)."""
    if not t:
        return "no trades recorded"
    why = []
    if t["share_paths_no_trade_after_stage0"] >= DEGENERATE or t["mean_turnover_per_stage"] < LOW_TURNOVER:
        why.append("buy and hold")
    if t["bank_share_stage0"] >= DEGENERATE or t["mean_bank_share"] >= DEGENERATE:
        why.append("everything in the bank")
    return ", ".join(why)


def slower(f, ref):
    return (f["change_1_20"] is not None and ref["change_1_20"] is not None and f["change_10_20"] is not None
            and ref["change_10_20"] is not None and f["change_1_20"] > 0 and f["change_10_20"] > 0
            and f["change_1_20"] >= SLOWER * ref["change_1_20"] and f["change_10_20"] >= SLOWER * ref["change_10_20"])


def choice(results):
    """(case or "none", the reasons, one line per fee)."""
    ref = load("portfolio100", results)
    if ref is None:
        return "none", ["no run of portfolio100"]
    ref = facts(ref)
    why = []
    for case, fee in (CASES[2], CASES[1]):
        d = load(case, results)
        if d is None:
            why.append("%g %%: no run" % (100 * fee))
            continue
        f = facts(d)
        s, g = slower(f, ref), degenerate(f["trades"])

        def times(a, b):
            return "%.2f" % (a / b) if a is not None and b else "undefined"
        why.append("%g %%: the relative change from 1 to 20 minutes is %s times and from 10 to 20 minutes %s times that with 0.1 %%, "
                   "so it %s clearly more slowly, and the policy is %s" % (
                       100 * fee, times(f["change_1_20"], ref["change_1_20"]), times(f["change_10_20"], ref["change_10_20"]),
                       "settles" if s else "does not settle", "degenerate (%s)" % g if g else "not degenerate"))
        if s and not g:
            return case, why
    return "none", why


def table(results):
    print("| | " + " | ".join("%g %%" % (100 * fee) for _, fee in CASES) + " |")
    print("|---" * (len(CASES) + 1) + "|")
    rows = [(c, load(c, results)) for c, _ in CASES]
    rows = [(c, facts(d) if d else None) for c, d in rows]

    def line(name, get, fmt):
        cells = []
        for _, f in rows:
            v = get(f) if f else None
            cells.append("-" if v is None else fmt % v)
        print("| %s | %s |" % (name, " | ".join(cells)))
    for t in TIMES:
        line("UB after %s" % ("10 s" if t == 10 else "%d min" % (t / 60)), lambda f, t=t: f["bound"][t], "%.4f")
    line("relative change, 1 to 20 min", lambda f: f["change_1_20"], "%.2e")
    line("relative change, 10 to 20 min", lambda f: f["change_10_20"], "%.2e")
    line("iterations in 20 min", lambda f: f["iterations"], "%d")
    line("stocks held at stage 0", lambda f: f["trades"].get("stocks_held_stage0"), "%d")
    line("largest weight at stage 0", lambda f: f["trades"].get("largest_weight_stage0"), "%.3f")
    line("bank share at stage 0", lambda f: f["trades"].get("bank_share_stage0"), "%.3f")
    line("mean bank share, stages 0 to 11", lambda f: f["trades"].get("mean_bank_share"), "%.3f")
    line("mean stocks traded per stage", lambda f: f["trades"].get("mean_stocks_traded_per_stage"), "%.2f")
    line("mean turnover per stage", lambda f: f["trades"].get("mean_turnover_per_stage"), "%.3f")
    line("share of paths without a trade after stage 0", lambda f: f["trades"].get("share_paths_no_trade_after_stage0"), "%.3f")
    line("mean terminal wealth on the 2,000 paths", lambda f: f["sim_mean"], "%.3f")
    line("standard error", lambda f: f["sim_se"], "%.3f")
    line("peak RSS (MB)", lambda f: f["maxrss_mb"], "%.0f")


def main():
    from common import RESULTS
    c, why = choice(RESULTS)
    if "--choice" in sys.argv:
        print(c)
        return
    table(RESULTS)
    print()
    for w in why:
        print("- " + w)
    print("\nChoice: %s" % c)


if __name__ == "__main__":
    main()
