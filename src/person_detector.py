"""
python src/person_detector.py ".\input\fight_scene.mp4" --output_path "output\fight_scene_out_gemini.mp4"   
"""


import cv2
import argparse
import os
import tempfile
import time
import json
from ultralytics import YOLO
import google.generativeai as genai
from dotenv import load_dotenv

# --- Gemini API Configuration ---
load_dotenv() # Load variables from .env file
try:
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not found in .env file or environment variables.")
    genai.configure(api_key=api_key)
except Exception as e:
    print(f"Error configuring Gemini API: {e}")
    exit()

# --- Video Processing Functions ---

def crop_and_pad(frame, box, output_size=(700, 900)):
    """Create a fixed-size crop around the person's bbox center, padding if necessary."""
    frame_h, frame_w, _ = frame.shape
    cx, cy, _, _ = map(int, box)
    crop_w, crop_h = output_size

    # Calculate top-left corner of the crop area
    x1 = cx - crop_w // 2
    y1 = cy - crop_h // 2

    crop_x1_in_frame = max(0, x1)
    crop_y1_in_frame = max(0, y1)
    crop_x2_in_frame = min(frame_w, x1 + crop_w)
    crop_y2_in_frame = min(frame_h, y1 + crop_h)

    cropped_part = frame[crop_y1_in_frame:crop_y2_in_frame, crop_x1_in_frame:crop_x2_in_frame]

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, (x1 + crop_w) - frame_w)
    pad_bottom = max(0, (y1 + crop_h) - frame_h)

    padded_crop = cv2.copyMakeBorder(cropped_part, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    return padded_crop

def analyze_video_chunk(video_path, guide_prompt):
    """Analyze a video chunk with Gemini using a detailed guide and return a single action label."""
    print(f"Analyzing chunk: {video_path}")
    try:
        video_bytes = open(video_path, 'rb').read()
        video_part = {'mime_type': 'video/mp4', 'data': video_bytes}

        model = genai.GenerativeModel(model_name="models/gemini-flash-latest")
        
        final_prompt = (
            f"{guide_prompt}\n\nAnalyze the provided video and return only the single most appropriate action label from the list."
        )
        
        response = model.generate_content([final_prompt, video_part])
        return response.text.strip()
    except Exception as e:
        print(f"Gemini API error: {e}")
        return "Analysis failed"

def process_video(video_path, output_path):
    """Process video, analyze with Gemini, and save the result."""
    model = YOLO('yolo11x.pt')
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    window_size_frames = int(3 * fps)
    overlap_frames = int(1 * fps)
    step_size_frames = int(2 * fps) # 3s window, 1s overlap = 2s step

    # Load action guide for the prompt
    try:
        with open('few_shot_samples/behavior.json', 'r') as f:
            metadata = json.load(f)
        
        guide_prompt = "You are a video analysis expert. You will be provided with a video where the people in video are performing actions such as fighting or not. Your task is to analyze the video and return only the single most appropriate action label from the list.\n\n---\n"
        for action, details in metadata['actions'].items():
            guide_prompt += f"ACTION: {action}\nDESCRIPTION: {details['description']}\n\n"
        guide_prompt += "---"
        print("Loaded guide promp is : ", guide_prompt)
    except Exception as e:
        print(f"Error loading or parsing metadata.json: {e}")
        return

    all_frames = []
    all_results = []
    print("Phase 1: Tracking person and buffering frames...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        all_frames.append(frame)
        results = model.track(frame, conf=0.7, classes=0, iou=0.7, persist=True, verbose=False)[0]
        all_results.append(results)
    print("Tracking complete.")

    actions = {}
    print("\nPhase 2: Analyzing video chunks with Gemini...")
    for i in range(0, len(all_frames), step_size_frames):
        window_end = min(i + window_size_frames, len(all_frames))
        chunk_frames = all_frames[i:window_end]
        chunk_results = all_results[i:window_end]
        
        cropped_chunk = []
        for frame, results in zip(chunk_frames, chunk_results):
            if results.boxes and results.boxes.is_track:
                for box, track_id in zip(results.boxes.xywh.cpu(), results.boxes.id.int().cpu().tolist()):
                    if track_id == 1:
                        cropped_chunk.append(crop_and_pad(frame, box))
                        break

        if not cropped_chunk:
            continue

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video_file:
            temp_video_path = temp_video_file.name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(temp_video_path, fourcc, fps, (700, 900))
        for frame in cropped_chunk:
            out.write(frame)
        out.release()

        action = analyze_video_chunk(temp_video_path, guide_prompt)
        os.remove(temp_video_path)
        print(f"Detected Action: {action}")
        
        # Associate action with the middle of the new content in the window
        action_timestamp = i + overlap_frames
        actions[action_timestamp] = action

        # Add a delay to respect API rate limits
        time.sleep(6)

    print("\nPhase 3: Displaying results and saving video...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    current_action = ""
    for i, frame in enumerate(all_frames):
        # Update the current action if a new one starts at this frame
        if i in actions:
            current_action = actions[i]

        # Check if the tracked person is present in the current frame and draw their bbox
        results_for_frame = all_results[i]
        person_in_frame = False
        if results_for_frame.boxes and results_for_frame.boxes.is_track:
            track_ids = results_for_frame.boxes.id.int().cpu().tolist()
            if 1 in track_ids:
                person_in_frame = True
                person_index = track_ids.index(1)
                box = results_for_frame.boxes.xyxy[person_index]
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Determine the label to display
        display_label = current_action #if person_in_frame else "idle"

        if display_label:
            cv2.putText(frame, display_label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        
        out_video.write(frame)
        cv2.imshow('Video Analysis', frame)
        if cv2.waitKey(int(1000/fps)) & 0xFF == ord('q'):
            break

    cap.release()
    out_video.release()
    cv2.destroyAllWindows()
    print(f"\nOutput video saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a video to detect and classify person actions.")
    parser.add_argument("video_path", help="Path to the input video file.")
    parser.add_argument("--output_path", help="Path to save the output video.", default="output/test.mp4")
    args = parser.parse_args()

    output_path = args.output_path
    if not output_path:
        base, ext = os.path.splitext(args.video_path)
        output_path = f"{base}_analyzed.mp4"

    process_video(args.video_path, output_path)
