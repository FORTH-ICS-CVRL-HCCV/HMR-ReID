#!/usr/bin/env python3
"""Per-frame detection JSON ({"video": {...}, "annotations": [{"frame_index", "objects": [{bbox
[x, y, w, h], confidence, category}]}]}) -> MOT-format detections for --det-file:
frame,-1,x,y,w,h,conf,-1,-1,-1 with 1-based frames.  The source's track ids are dropped
(the boxes are used as public detections).

    json_dets_to_mot.py IN.json OUT.txt [--min-conf 0.0]
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--min-conf", type=float, default=0.0)
    a = ap.parse_args()
    d = json.load(open(a.inp))
    n = 0
    with open(a.out, "w") as f:
        for ann in d["annotations"]:
            fr = int(ann["frame_index"]) + 1
            for o in ann.get("objects", []):
                if o.get("category", "person") != "person" or o.get("confidence", 1.0) < a.min_conf:
                    continue
                x, y, w, h = o["bbox"]
                if o.get("bbox_format", "xywh") != "xywh":
                    x, y, w, h = x, y, w - x, h - y          # xyxy
                f.write("%d,-1,%.2f,%.2f,%.2f,%.2f,%.4f,-1,-1,-1\n" % (fr, x, y, w, h, o.get("confidence", 1.0)))
                n += 1
    print(f"{a.out}: {n} boxes over {len(d['annotations'])} frames")


if __name__ == "__main__":
    main()
