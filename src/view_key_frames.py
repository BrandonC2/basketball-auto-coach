# show set/release/follow-through frames in a window

import cv2, json

video_path = "data/raw_videos/shot1.mp4"
phases_path = "data/labels/shot1.phases.json"

ph = json.load(open(phases_path))
frames = [("set", ph["set_f"]), ("release", ph["release_f"]), ("follow", ph["follow_f"])]

cap = cv2.VideoCapture(video_path)
for name, idx in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)          # jump to the frame
    ok, frame = cap.read()
    if not ok:
        print(f"couldn't read frame {idx} ({name})"); continue
    cv2.putText(frame, f"{name} #{idx}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    cv2.imshow("key frame", frame)
    cv2.waitKey(0)                                  # press a key to advance
cap.release()
cv2.destroyAllWindows()
