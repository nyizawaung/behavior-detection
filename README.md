Detecting behavior with CLIP 
#use other clip to get different accuracy, use Vit-L-14 for more complex action
python fight_clip_frame_only.py --source "source" --save "output path" --clip-model ViT-B-16 --clip-pretrained openai --size 224  --every-n 1 --thr 0.57 --vote-n 3 --device cuda --fp16 --show --behaviors fighting,nonfighting,standing

Detection behavior with Gemini API
# Gemini API key is required to run this file, add .env file and add GOOGLE_API_KEY = YOUR_GOOGLE_API_KEY
# Get Goolge API KEY here -> https://aistudio.google.com/api-keys
# for other action, can update the few_shot_samples/behavior.json
python src/person_detector.py "source" --output_path "output path"
