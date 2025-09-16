# heuristic phase detection from per-frame pose keypoints
# outputs set, release, follow-through frame indices

import argparse, json, numpy as np, os

# COCO indexing (17 kp):
# 5=L shoulder, 6=R shoulder, 7=L elbow, 8=R elbow, 9=L wrist, 10=R wrist
# 11=L hip, 12=R hip, 13=L knee, 14=R knee, 15=L ankle, 16=R ankle

def load_seq(pose_json):
    d = json.load(open(pose_json))
    arr = []
    for r in d:
        if r["kps"] is None:
            arr.append(np.full((17,3), np.nan, dtype=float))
        else:
            arr.append(np.array(r["kps"], dtype=float))
    return np.stack(arr)

def smooth(x, w=7):
    x = np.asarray(x, dtype=float)
    if len(x) < 3: 
        return x
    m = np.isnan(x)
    if m.any():
        # forward fill then back fill
        idx = np.where(~m, np.arange(len(x)), 0)
        np.maximum.accumulate(idx, out=idx)
        x = x.copy()
        x[m] = x[idx[m]]
    kern = np.ones(w)/w
    return np.convolve(x, kern, mode='same')

def angle(a,b,c):
    ba, bc = a-b, c-b
    denom = (np.linalg.norm(ba)*np.linalg.norm(bc)+1e-6)
    cosv = np.dot(ba,bc)/denom
    cosv = np.clip(cosv, -1, 1)
    return float(np.degrees(np.arccos(cosv)))

def choose_side(seq):
    lw = np.nanmean(seq[:, 9, 2])   # left wrist conf
    rw = np.nanmean(seq[:,10, 2])   # right wrist conf
    use_right = (rw >= lw)
    if use_right:
        SH, EL, WR, HP, KN, AN = 6, 8, 10, 12, 14, 16
    else:
        SH, EL, WR, HP, KN, AN = 5, 7, 9, 11, 13, 15
    return SH, EL, WR, HP, KN, AN

def local_minimum(x, start, end):
    # find index of a local minimum (valley) inside [start, end)
    # we prefer a point where slope changes from negative -> positive
    start = max(1, start); end = min(len(x)-1, end)
    seg = x[start:end]
    if len(seg) < 3:
        return start
    dx = np.gradient(seg)
    # candidate: where dx crosses from <0 to >0 and value is near min
    candidates = []
    for i in range(1, len(seg)-1):
        if dx[i-1] < 0 and dx[i] > 0:
            candidates.append((seg[i], i))
    if candidates:
        # choose the deepest valley among candidates
        _, i_local = min(candidates, key=lambda t: t[0])
        return start + i_local
    # fallback: global min in window
    return start + int(np.nanargmin(seg))

def clamp_order(set_f, rel_f, fol_f, min_gap=2):
    # enforce ordering and minimal spacing
    rel_f = max(rel_f, set_f + min_gap)
    fol_f = max(fol_f, rel_f + min_gap)
    return set_f, rel_f, fol_f

def extract_phase_times(pose_json, fps=30, debug=False):
    # load sequence
    seq = load_seq(pose_json)
    T = len(seq)

    # choose side
    SH, EL, WR, HP, KN, AN = choose_side(seq)

    # signals
    wrist_y = seq[:, WR, 1]
    knee_a = []
    for i in range(T):
        k = seq[i]
        if np.isnan(k[KN,0]): 
            knee_a.append(np.nan)
            continue
        knee_a.append(angle(k[HP,:2], k[KN,:2], k[AN,:2]))
    knee_a = np.array(knee_a, dtype=float)

    # smooth
    wy = smooth(wrist_y, w=7)
    ka = smooth(knee_a, w=7)
    vy = np.gradient(wy)  # wrist vertical velocity

    # ignore edges: skip first/last ~0.3s to avoid boundary artifacts
    edge = int(0.3 * fps)
    lo = max(0, edge)
    hi = max(lo+3, T - edge)

    # --- SET: robust knee valley inside central window ---
    set_idx = local_minimum(ka, lo, hi)

    # --- RELEASE: max upward wrist velocity after set within ~0.8s ---
    rel_lo = min(T-1, set_idx + 1)
    rel_hi = min(T, set_idx + int(0.8*fps))
    if rel_hi - rel_lo >= 3:
        rel_win = vy[rel_lo:rel_hi]
        rel_off = int(np.nanargmax(rel_win))
        release_idx = rel_lo + rel_off
    else:
        release_idx = min(set_idx + 5, T-1)

    # require some minimum upward velocity; otherwise shift to the next local max
    if vy[release_idx] < 0.05:  # small threshold (pixels/frame)
        # try to find a later positive peak within next 0.5s
        alt_hi = min(T, release_idx + int(0.5*fps))
        if alt_hi - release_idx > 3:
            rel2 = vy[release_idx:alt_hi]
            release_idx = release_idx + int(np.nanargmax(rel2))

    # --- FOLLOW-THROUGH: wrist y peak after release within ~1.5s ---
    ft_lo = min(T-1, release_idx + 1)
    ft_hi = min(T, release_idx + int(1.5*fps))
    if ft_hi - ft_lo >= 3:
        ft_win = wy[ft_lo:ft_hi]
        ft_off = int(np.nanargmax(ft_win))
        follow_idx = ft_lo + ft_off
    else:
        follow_idx = min(release_idx + 5, T-1)

    # enforce ordering + gaps
    set_idx, release_idx, follow_idx = clamp_order(set_idx, release_idx, follow_idx, min_gap=2)

    if debug:
        valid_ratio = float(np.isfinite(knee_a).mean())
        print(f"[debug] T={T} window=[{lo},{hi}) valid_knee={valid_ratio:.2f} "
              f"set={set_idx} vy@rel={vy[release_idx]:.3f} follow={follow_idx}")

    return {"set_f": int(set_idx), "release_f": int(release_idx), "follow_f": int(follow_idx)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True, help="data/poses/shot1.pose.json")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", required=True, help="data/labels/shot1.phases.json")
    ap.add_argument("--debug", action="store_true", help="print signal stats")
    args = ap.parse_args()

    t = extract_phase_times(args.pose, fps=args.fps, debug=args.debug)

    # ensure output directory exists (quality of life)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with open(args.out, "w") as f:
        json.dump(t, f)
    print(f"[phases] {t} -> saved {args.out}")

if __name__ == "__main__":
    main()
