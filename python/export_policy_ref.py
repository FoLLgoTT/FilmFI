"""Reference decisions of filmvfi.policy.ShotPolicy for the C++ port (filter/tools/policy_test.cpp).

Generates sequences of pair statistics that exercise every branch (all cut rules, vetoes, small
and large motion) and writes them with the expected decisions per mode as plain text:

  <mode> <lookahead> <pairs>                 (mode: off, 1-5, custom:<strength>; "+fast": blend on fast motion)
  <raw_err> <warp_err> <warp_ratio> <hist_corr> <structure> <anchor> <pan> <black_b> <motion_p50> <motion_p95> <cut> <level> <strength> <reason> <black>
  ...

Usage: python python/export_policy_ref.py [--out build/policy_ref.txt] [--pairs 3000] [--seed 1]
"""
import argparse
import os
import random

from filmvfi.policy import MODES, CutDetector, ShotPolicy
from filmvfi.realtime import PairStats


def scenes(n: int, rng: random.Random):
    """Random shots: each with its own motion level, flow quality and occasional bad pairs (vetoes)."""
    out, dark = [], False
    while len(out) < n:
        length = rng.choice([1, 2, 3, 5, 8, 13, 20, 40, 80, 150])
        motion = rng.choice([0.001, 0.004, 0.01, 0.02, 0.03, 0.05, 0.1])
        ratio = rng.choice([0.1, 0.3, 0.45, 0.6, 0.85, 1.0])
        steady = rng.uniform(0.08, 0.2) if rng.random() < 0.2 else 0.0
        whip = rng.uniform(0.03, 0.15) if not steady and rng.random() < 0.2 else 0.0
        passing = rng.randrange(1, length) if length > 3 and not steady and not whip and rng.random() < 0.3 else -1
        was_dark, dark = dark, not steady and not whip and passing < 0 and rng.random() < 0.3
        for k in range(length):
            st = PairStats()
            if k == 0 and out:
                # cut: one of the three rules
                u = rng.random()
                if u < 0.15:
                    # warp jump: moving shots of similar brightness, raw_err below 3x the median
                    st.raw_err, st.warp_ratio, st.hist_corr = 0.06 + rng.random() * 0.05, 0.82 + rng.random() * 0.15, 0.8
                elif u < 0.35:
                    st.raw_err, st.warp_ratio, st.hist_corr = 0.2 + rng.random() * 0.2, 0.85 + rng.random() * 0.2, 0.9
                elif u < 0.7:
                    # jump: small mean difference (HDR, similar shots), but far above the previous pairs
                    st.raw_err, st.warp_ratio, st.hist_corr = 0.045 + rng.random() * 0.07, 0.82 + rng.random() * 0.2, 0.9
                else:
                    st.raw_err, st.warp_ratio, st.hist_corr = 0.05, 0.5, 0.3 + rng.random() * 0.29
            else:
                st.raw_err = 0.005 + rng.random() * 0.05
                st.warp_ratio = max(0.0, ratio + rng.gauss(0, 0.12))
                if rng.random() < 0.03:
                    st.warp_ratio = 0.95 + rng.random() * 0.3      # veto candidate
                st.hist_corr = 0.95 + rng.random() * 0.05 if rng.random() < 0.9 else rng.random()
            st.structure = 0.44 + rng.random() * 0.5 if rng.random() < 0.2 else rng.choice([-1.0, rng.random() * 0.42])
            st.anchor = rng.random() * 0.4 if rng.random() < 0.2 else -1.0
            st.black_b = 1.0 if rng.random() < 0.2 else rng.random() * 0.99
            st.warp_err = st.warp_ratio * st.raw_err
            st.motion_p95 = max(0.0, motion * (0.6 + rng.random() * 0.8))
            st.motion_p50 = st.motion_p95 * (rng.random() * 0.5 if rng.random() < 0.3 else 0.5 + rng.random() * 0.45)
            if steady and k:
                # fast flight over a rich picture: every pair differs like a cut; now and then one stands out (jump)
                st.raw_err = steady * (0.8 + rng.random() * 0.4) * (rng.choice([1.6, 3.0]) if rng.random() < 0.05 else 1.0)
                st.warp_ratio, st.hist_corr = 0.57 + rng.random() * 0.15, 0.97 + rng.random() * 0.03
                st.structure, st.anchor = 0.3 + rng.random() * 0.12, rng.random() * 0.4
                st.warp_err = st.warp_ratio * st.raw_err
                st.motion_p95 = 0.08 + rng.random() * 0.04
                st.motion_p50 = st.motion_p95 * (0.3 + rng.random() * 0.4)
            elif whip and k:
                # whip pan: motion beyond the network, every pair looks like a cut without a match; sometimes one stands out
                st.raw_err = whip * (0.7 + rng.random() * 0.6) * (3.0 if rng.random() < 0.05 else 1.0)
                st.warp_ratio, st.hist_corr = 0.65 + rng.random() * 0.3, 0.83 + rng.random() * 0.17
                st.structure, st.anchor = 0.18 + rng.random() * 0.15, rng.random() * 0.03
                st.warp_err = st.warp_ratio * st.raw_err
                st.motion_p95 = 0.08 + rng.random() * 0.06
                st.motion_p50 = st.motion_p95 * (0.2 + rng.random() * 0.6)
            if dark and k:
                st.raw_err, st.structure = 0.005 + rng.random() * 0.005, 0.5 + rng.random() * 0.5
                st.warp_err = st.warp_ratio * st.raw_err
            if k == 0 and out and was_dark:
                # cut between calm dark shots: small difference, hardly any structure
                st.raw_err, st.warp_ratio, st.hist_corr = 0.012 + rng.random() * 0.02, 0.7 + rng.random() * 0.25, 0.99 + rng.random() * 0.01
                st.structure, st.anchor = 0.05 + rng.random() * 0.15, -1.0
                st.warp_err = st.warp_ratio * st.raw_err
                st.motion_p95, st.motion_p50 = 0.05 + rng.random() * 0.03, 0.005 + rng.random() * 0.03
            if passing > 0 and passing <= k < passing + 2:
                # something large passes close to the camera: two pairs with large differences, the second at times found as a jump
                st.raw_err = (0.04 if k == passing else 0.06) * (0.8 + rng.random() * 0.5)
                st.warp_ratio, st.hist_corr = 0.7 + rng.random() * 0.15, 0.82 + rng.random() * 0.18
                st.structure, st.anchor = 0.27 + rng.random() * 0.15, rng.random() * 0.2
                st.warp_err = st.warp_ratio * st.raw_err
            if passing > 0 and k == passing + 2 and rng.random() < 0.5:
                # cut between blurred pictures: no shift matches
                st.raw_err, st.warp_ratio, st.hist_corr = 0.08 + rng.random() * 0.06, 0.65 + rng.random() * 0.3, 0.7 + rng.random() * 0.3
                st.structure, st.anchor = 0.2 + rng.random() * 0.1, rng.random() * 0.04
                st.warp_err = st.warp_ratio * st.raw_err
                st.motion_p95, st.motion_p50 = 0.1, 0.02 + rng.random() * 0.05
            out.append(st)
    out = out[:n]
    pans = random.Random(7)   # of its own, so that the other statistics stay the same
    for st in out:
        st.pan = pans.random() if st.anchor >= 0 and pans.random() < 0.3 else -1.0
    det = CutDetector()
    for st in out:
        st.cut = det.push(st)
        st.jump = det.jump
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "policy_ref.txt"))
    ap.add_argument("--pairs", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    stats = scenes(a.pairs, rng)
    runs = [(m, 0.6, False) for m in MODES] + [("custom", c, False) for c in (0.05, 0.25, 0.75, 1.0)]
    runs += [("3", 0.6, True), ("5", 0.6, True), ("custom", 0.75, True), ("off", 0.6, True)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        for mode, custom, fast in runs:
            for lookahead in (0, 2):
                pol = ShotPolicy(mode, lookahead, custom, fast=fast)
                for st in stats:
                    pol.push(st)
                    pol.ready(False)
                pol.ready(True)
                name = (f"custom:{custom}" if mode == "custom" else mode) + ("+fast" if fast else "")
                f.write(f"{name} {lookahead} {len(stats)}\n")
                for st, d in zip(stats, pol.decisions):
                    f.write(f"{st.raw_err!r} {st.warp_err!r} {st.warp_ratio!r} {st.hist_corr!r} {st.structure!r} {st.anchor!r} {st.pan!r} {st.black_b!r} {st.motion_p50!r} "
                            f"{st.motion_p95!r} {int(st.cut)} {d.level!r} {d.strength!r} {d.reason} {int(d.black)}\n")
    print(f"{a.out}: {len(runs) * 2} runs of {len(stats)} pairs")


if __name__ == "__main__":
    main()
