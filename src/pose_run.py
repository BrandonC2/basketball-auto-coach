# run YOLOv8-Pose on a video and save keypoints per frame to JSON
# design goals:
# - tiny surface area: one function 'run_pose(video_path, out_json, ...)'
# - predictable output: list of {"frame": i, "kps":[[x,y,conf], ...] or None}
# - speed/robustness: resize long side to 'imgsz', pick highest-confidence person only

import argparse, json, cv2, numpy as np, os
import torch
from ultralytics import YOLO

def run_pose(video_path, out_json, imgsz=640, conf=0.4, device=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    # 'yolov8n-pose.pt' is the smallest variant -> faster on CPUs and most GPUs.
    #      We prioritize iteration speed over tiny accuracy gains from bigger models.
    model = YOLO("yolov8n-pose.pt")
    if device is not None:
        model.to(device)

    results = []
    idx = 0 # index

    # No gradients needed for inference -> less overhead.
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Keep aspect ratio, scale by longest side; stabilizes runtime
            # and preserves geometry for angle calculations.
            h, w = frame.shape[:2]
            long_side = float(max(h, w))
            if long_side == 0.0:
                results.append({"frame": idx, "kps": None})
                idx += 1
                continue
            scale = float(imgsz) / long_side
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            frame_small = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # conf trims low-confidence detections in noisy frames.
            pred = model.predict( # results a list (1 reulst per image); we use [0]
                source=frame_small,
                imgsz=imgsz, 		# model's internal letterboxing size 
                conf=conf,	 		# filters weak detections
                verbose=False
            )[0]

            # pick highest-confidence person if any
            boxes = pred.boxes
            kps_obj = pred.keypoints  # Keypoints or None

            have_people = (
                (boxes is not None) and (boxes.conf is not None) and (len(boxes) > 0) and
                (kps_obj is not None) and (kps_obj.data is not None) and (kps_obj.data.shape[0] > 0)
            )

            if have_people:
                confs = boxes.conf.detach().cpu().numpy()
                i = int(np.argmax(confs))

                # shape: (num_kp, 3) -> x, y, conf
                kps = kps_obj.data[i].detach().cpu().numpy()

                #  Downstream features expect original pixel coordinates.
                #      We rescale from resized frame back to original frame.
                kps[:, :2] = kps[:, :2] / scale

                # Convert to Python lists for JSON
                results.append({"frame": idx, "kps": kps.tolist()})
            else:
                #  Keep placeholder so frame indices line up across the pipeline.
                results.append({"frame": idx, "kps": None})

            idx += 1
            if idx % 50 == 0:
                #  Lightweight progress helps on longer clips.
                print(f"[pose] processed {idx} frames")

    cap.release()

    # ensure output directory exists  
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    # write json
    with open(out_json, "w") as f:
        json.dump(results, f)
    print(f"[pose] saved: {out_json}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path to input .mp4")
    ap.add_argument("--out", required=True, help="output json path, e.g., data/poses/shot1.pose.json")
    ap.add_argument("--imgsz", type=int, default=640)   # cap the longest side; speed/accuracy knob
    ap.add_argument("--conf", type=float, default=0.4)  # filter weak detections
    ap.add_argument("--device", type=str, default=None, help="e.g., 'cpu', 'cuda', or 'mps'")
    args = ap.parse_args()

    run_pose(args.video, args.out, imgsz=args.imgsz, conf=args.conf, device=args.device)

# from root, run:
#  -m pose_run.py --video data/raw_videos/shot1.mp4 --out data/poses/shot1.pose.json
