# compute per-shot features using poses + phase timestamps
# outputs one CSV row (append) and prints the dict

import argparse, json, numpy as np, pandas as pd, os

# COCO indices
L_SH, R_SH = 5, 6
L_EL, R_EL = 7, 8
L_WR, R_WR = 9, 10
L_HP, R_HP = 11, 12
L_KN, R_KN = 13, 14
L_AN, R_AN = 15, 16

def angle(a,b,c):
    # angle at b
    ba, bc = a-b, c-b
    denom = (np.linalg.norm(ba)*np.linalg.norm(bc)+1e-6)
    cosv = np.dot(ba,bc)/denom
    cosv = np.clip(cosv, -1, 1)
    return float(np.degrees(np.arccos(cosv)))

def load_seq(pose_json):
    d = json.load(open(pose_json))
    arr = []
    for r in d:
        if r["kps"] is None:
            arr.append(np.full((17,3), np.nan))
        else:
            arr.append(np.array(r["kps"], dtype=float))
    return np.stack(arr)

def choose_side(seq):
    # pick left or right by mean wrist confidence
    lw = np.nanmean(seq[:, L_WR, 2])
    rw = np.nanmean(seq[:, R_WR, 2])
    return ("right" if (rw >= lw) else "left")

def elbow_angle(seq, idx, side):
    k = seq[idx]
    if side == "right":
        return angle(k[R_SH,:2], k[R_EL,:2], k[R_WR,:2])
    else:
        return angle(k[L_SH,:2], k[L_EL,:2], k[L_WR,:2])

def knee_angle(seq, idx, side):
    k = seq[idx]
    if side == "right":
        return angle(k[R_HP,:2], k[R_KN,:2], k[R_AN,:2])
    else:
        return angle(k[L_HP,:2], k[L_KN,:2], k[L_AN,:2])

def wrist_snap_velocity(seq, idx, side):
    # average dy/dt around release frame
    if side == "right":
        wy = seq[:, R_WR, 1]
    else:
        wy = seq[:, L_WR, 1]
    vy = np.gradient(wy)
    s, e = max(0, idx-2), min(len(vy)-1, idx+2)
    return float(np.nanmean(vy[s:e+1]))

def shoulder_hip_tilt(seq, idx, side):
    # angle of shoulder->hip vs horizontal
    k = seq[idx]
    if side == "right":
        sh, hp = k[R_SH,:2], k[R_HP,:2]
    else:
        sh, hp = k[L_SH,:2], k[L_HP,:2]
    v = hp - sh
    ref = np.array([1.0, 0.0])
    denom = (np.linalg.norm(v)*np.linalg.norm(ref)+1e-6)
    cosv = np.dot(v, ref)/denom
    cosv = np.clip(cosv, -1, 1)
    return float(np.degrees(np.arccos(cosv)))  # 0 ~ horizontal to +x

def features_for_shot(pose_json, phases_json):
    seq = load_seq(pose_json)
    side = choose_side(seq)
    ph = json.load(open(phases_json))
    s, r, f = ph["set_f"], ph["release_f"], ph["follow_f"]

    feats = {
        "side": side,
        "elbow_angle_set": elbow_angle(seq, s, side),
        "knee_angle_set": knee_angle(seq, s, side),
        "elbow_angle_release": elbow_angle(seq, r, side),
        "wrist_snap_vel": wrist_snap_velocity(seq, r, side),
        "shoulder_hip_tilt_set": shoulder_hip_tilt(seq, s, side),
        "knee_range": float(
            np.nanmin([knee_angle(seq, i, side) for i in range(max(0, s-5), min(len(seq), s+6))]) -
            np.nanmin([knee_angle(seq, i, side) for i in range(max(0, r-5), min(len(seq), r+6))])
        ),
    }
    return feats

def append_csv(row_dict, out_csv):
    df = pd.DataFrame([row_dict])
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    if os.path.exists(out_csv):
        df.to_csv(out_csv, mode='a', header=False, index=False)
    else:
        df.to_csv(out_csv, index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True)
    ap.add_argument("--phases", required=True)
    ap.add_argument("--out", default="outputs/features.csv")
    ap.add_argument("--tag", default="shot1")
    args = ap.parse_args()

    feats = features_for_shot(args.pose, args.phases)
    feats = {"tag": args.tag, **feats}
    print(json.dumps(feats, indent=2))
    append_csv(feats, args.out)
    print(f"[features] appended to {args.out}")
