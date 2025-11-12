#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Frame-only Fighting Detector (OpenCLIP, no YOLO, no tracking)

- Reads a video.
- For each frame (optionally every Nth), classify the WHOLE frame with CLIP.
- If "fighting" prob >= --thr, overlay BIG "FIGHTING" alert.
- Optional short majority vote (--vote-n) to steady flicker.
- Optional JSON log and MP4 save.

Usage:
    python fight_clip_frame_only.py --source "source" --save "test1_out.mp4" --clip-model ViT-B-16 --clip-pretrained openai --size 224  --every-n 1 --thr 0.57 --vote-n 3 --device cuda --fp16 --show --behaviors fighting,nonfighting,standing
    
"""

import argparse, json, time
from collections import deque
from typing import Sequence, Tuple, Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
import open_clip

# ---------- CLIP normalization ----------
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)

# ---------- Prompt Bank (helps stabilize softmax) ----------
PROMPT_BANK: Dict[str, Tuple[str, ...]] = {
    "fighting": (
        "two people are fighting physically",
        "there is a fighting scene in this photo",
        "people are pushing and hitting each other",
        "two person fighting each other with punches and kicks",
        "people are fighting physically in the photo",
        "people are hurting each other in the photo",
    ),
    "standing": (
        "a person standing upright",
        "standing still, not engaged in any action",
    ),
    "sitting": (
        "a person sitting down",
        "someone seated",
        "a person is sitting on a chair"
    ),
    "nonfighting":(
        "fighting is not happening in this photo",
        "people are not fighting in this scene",
        "no fighting is occuring in the photo",
        "there is no fighting in the photo",
        "there is no physical fighting in the photo",
        "people continue their activities without fighting",
        "no one is engaged in fighting",
        "no one is physically fighting",
        "no one is physically fighting in the photo",
        "no one is physically fighting in this photo",
    )
}

# ---------- Lightweight CLIP preprocessing (no numpy copies) ----------
def _pil_to_chw_tensor_no_numpy(pil: Image.Image, device: str, dtype: torch.dtype) -> torch.Tensor:
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    w, h = pil.size
    buf = pil.tobytes()
    t = torch.frombuffer(memoryview(buf), dtype=torch.uint8)
    t = t.view(h, w, 3).permute(2, 0, 1).contiguous().to(device)
    if dtype == torch.float16:
        t = t.half().div_(255.0)
    else:
        t = t.float().div_(255.0)
    return t

def _resize_short_side(img_chw: torch.Tensor, size: int) -> torch.Tensor:
    _, h, w = img_chw.shape
    if h == 0 or w == 0:
        return img_chw
    scale = float(size) / float(min(h, w))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    return torch.nn.functional.interpolate(
        img_chw.unsqueeze(0), size=(nh, nw), mode="bilinear", align_corners=False
    ).squeeze(0)

def _center_crop(img_chw: torch.Tensor, out: int) -> torch.Tensor:
    _, h, w = img_chw.shape
    if h < out or w < out:
        pad_h = max(0, out - h)
        pad_w = max(0, out - w)
        img_chw = torch.nn.functional.pad(img_chw, (0, pad_w, 0, pad_h), mode="replicate")
        _, h, w = img_chw.shape
    y0 = (h - out) // 2
    x0 = (w - out) // 2
    return img_chw[:, y0:y0 + out, x0:x0 + out]

def _normalize_clip(img_chw: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=img_chw.dtype, device=img_chw.device).view(3, 1, 1)
    std_t  = torch.tensor(std,  dtype=img_chw.dtype, device=img_chw.device).view(3, 1, 1)
    return (img_chw - mean_t) / std_t

# ---------- CLIP frame classifier ----------
class ClipFrameClassifier:
    """
    Classifies a full frame into labels (softmax over prompts).
    Use probs['fighting'] to trigger an alert.
    """
    def __init__(
        self,
        labels: List[str],
        prompt_bank: Dict[str, Tuple[str, ...]],
        model_name: str,
        pretrained: str,
        img_size: int,
        device: str,
        use_fp16: bool,
    ):
        self.labels = labels
        self.img_size = int(img_size)
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        # Flatten prompts and keep spans per label for averaging
        all_prompts: List[str] = []
        self.prompt_spans: List[Tuple[int, int, int]] = []  # (label_idx, start, end)
        for li, lab in enumerate(self.labels):
            print("Preparing prompts for label:", lab)
            prompts = prompt_bank.get(lab) or (lab.replace("_", " "),)
            start = len(all_prompts)
            all_prompts.extend(prompts)
            end = len(all_prompts)
            self.prompt_spans.append((li, start, end))
        print(self.prompt_spans, " all promptts", all_prompts)
        self.model, _, _ = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        if use_fp16 and self.device == "cuda":
            self.model = self.model.half()
        self.dtype = next(self.model.parameters()).dtype

        tok = open_clip.get_tokenizer(model_name)(all_prompts).to(self.device)
        with torch.no_grad():
            txt = self.model.encode_text(tok)
            if self.dtype == torch.float16 and txt.dtype == torch.float32:
                txt = txt.half()
            self.txt = txt / txt.norm(dim=-1, keepdim=True)
        print(self.txt, " txt tensor ")
        self.last_ms = -1.0

    @torch.inference_mode()
    def score_frame_bgr(self, frame_bgr: np.ndarray) -> Dict[str, float]:
        pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        x = _pil_to_chw_tensor_no_numpy(pil, self.device, self.dtype)
        x = _resize_short_side(x, self.img_size)
        x = _center_crop(x, self.img_size)
        x = _normalize_clip(x, _CLIP_MEAN, _CLIP_STD)
        X = x.unsqueeze(0)  # [1,3,H,W]

        if self.device == "cuda":
            se, ee = torch.cuda.Event(True), torch.cuda.Event(True)
            se.record()

        f = self.model.encode_image(X)            # [1,D]
        f = f / f.norm(dim=-1, keepdim=True)
        logits = 100.0 * (f @ self.txt.T)         # [1, total_prompts]

        # Average logits across prompts of the same label
        label_logits = []
        for (_, s, e) in self.prompt_spans:
            label_logits.append(logits[:, s:e].mean(dim=1))  # [1]
        label_logits = torch.stack(label_logits, dim=1)       # [1, L]
        probs = label_logits.softmax(dim=-1)[0]               # [L]

        if self.device == "cuda":
            ee.record(); torch.cuda.synchronize()
            self.last_ms = float(se.elapsed_time(ee))
        else:
            self.last_ms = -1.0

        return {lab: float(probs[i].item()) for i, lab in enumerate(self.labels)}

def draw_alert(frame, text="FIGHTING", prob=0.0):
    h, w = frame.shape[:2]
    label = f"{text} {prob:.2f}"
    # Red banner
    cv2.rectangle(frame, (10+50, 10+50), (10 + 300 + 50, 60+50), (0, 0, 255), -1)
    cv2.putText(frame, label, (20+50, 48+50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=str, required=True, help="Video path or RTSP URL")
    ap.add_argument("--save", type=str, default="", help="Optional output video path (with overlays)")
    ap.add_argument("--save-original", type=str, default="", help="Optional path to save original video stream")
    ap.add_argument("--show", action="store_true", help="Show window")
    ap.add_argument("--json-out", type=str, default="", help="Optional per-frame JSON log")

    # CLIP settings
    ap.add_argument("--clip-model", type=str, default="ViT-B-32")
    ap.add_argument("--clip-pretrained", type=str, default="laion2b_s34b_b79k")
    ap.add_argument("--size", type=int, default=224, help="CLIP input size")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--fp16", action="store_true", help="Use FP16 on CUDA")

    # Labels & decision
    ap.add_argument("--behaviors", type=str, default="fighting,standing,sitting",
                    help="Comma-separated labels; we use 'fighting' prob for the alert")
    ap.add_argument("--thr", type=float, default=0.75, help="Probability threshold for 'fighting'")
    ap.add_argument("--every-n", type=int, default=1, help="Run CLIP every Nth frame")
    ap.add_argument("--vote-n", type=int, default=1, help="Majority vote over last N frames (1 disables)")

    args = ap.parse_args()
    labels = [x.strip() for x in args.behaviors.split(",") if x.strip()]
    #assert "fighting" in labels, "--behaviors must include 'fighting'"

    clf = ClipFrameClassifier(
        labels=labels,
        prompt_bank=PROMPT_BANK,
        model_name=args.clip_model,
        pretrained=args.clip_pretrained,
        img_size=args.size,
        device=args.device,
        use_fp16=args.fp16,
    )

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {args.source}")

    writer = None
    original_writer = None
    
    # Get video properties
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 25.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup writer for processed video (with overlays)
    if args.save:
        writer = cv2.VideoWriter(args.save, fourcc, fps, (W, H))
        if not writer.isOpened():
            print("[WARN] Could not open processed video writer; continuing without saving.")
            writer = None
    
    # Setup writer for original video stream
    if args.save_original:
        original_writer = cv2.VideoWriter(args.save_original, fourcc, fps, (W, H))
        if not original_writer.isOpened():
            print("[WARN] Could not open original video writer; continuing without saving original.")
            original_writer = None

    want_json = bool(args.json_out)
    json_log = []
    t0 = time.time()
    fcount = 0

    vote_q = deque(maxlen=max(1, args.vote_n))

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            fcount += 1

            # Save original frame (before any overlays)
            if original_writer is not None:
                original_writer.write(frame.copy())

            fighting_prob = 0.0
            frame_fight = False
            #frame_nonfight = False

            if (fcount % args.every_n) == 0:
                probs = clf.score_frame_bgr(frame)
                print(probs, " probs dict for frame ", fcount)
                fighting_prob = probs.get("fighting", 0.0)
            #    nonfighting_prob = probs.get("nonfighting", 0.0)
                frame_fight = (fighting_prob >= args.thr)
            #    frame_nonfight = (nonfighting_prob >= args.thr)

                # Print fighting probability for each processed frame
                print(f"Frame {fcount}: Fighting prob = {fighting_prob:.4f}")

            # majority vote (optional)
            if args.vote_n > 1:
                vote_q.append(frame_fight)
                voted = (sum(1 for v in vote_q if v) >= (len(vote_q)//2 + 1))
                print(voted, " voted from ", list(vote_q), " for frame ", fcount)
            else:
                voted = frame_fight

            # overlays
            dt = time.time() - t0
            fps_text = f"FPS: {fcount/dt:.1f}, frame: {fcount}"
            cv2.putText(frame, fps_text, (10 + 30, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 200, 20), 2, cv2.LINE_AA)

            if clf.last_ms > 0:
                cv2.putText(frame, f"CLIP encode: {clf.last_ms:.1f} ms",
                            (10 + 30, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 200, 20), 2, cv2.LINE_AA)

            if voted:
                draw_alert(frame, "FIGHTING", fighting_prob)

            if want_json:
                json_log.append({
                    "frame": fcount,
                    "fighting_prob": float(fighting_prob),
                    "fighting_alert": bool(voted),
                })

            if args.show:
                cv2.imshow("CLIP Frame-Only Fighting Detector", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            if writer is not None:
                writer.write(frame)

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if original_writer is not None:
            original_writer.release()
        if args.show:
            cv2.destroyAllWindows()
        if want_json:
            try:
                with open(args.json_out, "w", encoding="utf-8") as f:
                    json.dump(json_log, f, ensure_ascii=False, indent=2)
            except Exception as e:
                print(f"[WARN] Failed to write JSON: {e}")

if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    main()
