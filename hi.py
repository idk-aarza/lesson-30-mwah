from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration, AutoTokenizer, AutoModelForSeq2SeqLM
from google.colab import files
from colorama import Fore, Style, init

init(autoreset= True)

device= "cuda" if torch.cuda.is_available() else "cpu"
dtype= torch.float1y if device == "cuda" else torch.float32

BLIP_MODEL_ID= "Salesforce/blip-image-captiptioning-base" 

processor = BlipProcessor.from_pretrained(BLIP_MODEL_ID)
blip = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_ID, torch_dtype=dtype).to(device).eval()

T5_ID = "google/flan-t5-small"
t5_tokenizer = AutoTokenizer.from_pretrained(T5_ID)
t5 = AutoModelForSeq2SeqLM.from_pretrained(T5_ID).to(device).eval()

def generate_blip_caption(img: Image.Image, prompt: str | None= None, max_new_tokens=30, num_beams=6):
    """High-precision BLIP caption with strong decoding settings."""
    inputs= processor(images=img, text=prompt, return_tensors="pt").to(device, dtype=dtype)
    with torch.no_grad():
        output_ids= blip.generate(
            **inputs, max_new_tokens=max_new_tokens, num_beams=num_beams,
            length_penalty=1.0,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            early_stopping=True
        )
        caption= processor.decode(output_ids[0], skip_special_tokens=True).strip()
        return caption
def expand_with_t5(text: str, approx_words:int):
    "''Make a precise 30/50 word version locally."""
    prompt = f"Write a precise description of about {approx_words} words:\n{text}"
    enc = t5_tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out=t5.generate(
            **enc, max_new_tokens=approx_words + 20, num_beams=4,
            length_penalty=1.0,
            repitition_penalty=1.15,
            no_repeat_ngram_size=3
        )
    return t5_tokenizer.decode(out[0], skip_special_tokens=True).strip()
def first_n_words(text, n):
    return " ".join(text.split()[:n])

print("Upload an image (jpg/png)…")
uploaded = files.upload()
image_path = next(iter(uploaded))
image = Image.open(image_path).convert("RGB")

base = generate_blip_caption(image)
object_focus = generate_blip_caption(image, prompt="a photo of")
detailed = generate_blip_caption(image, prompt="A detailed description of this image:")

candidates = [base, object_focus, detailed]
best = max(candidates, key=lambda s: len(set(s.lower().split())))

print(Fore.YELLOW + Style.BRIGHT + "Candidate captions:")
for i, c in enumerate(candidates, 1):
    print(f"{i}. {c}")
print(Fore.GREEN + Style.BRIGHT + f"\nChosen caption → {best}\n")

caption_5 = first_n_words(best, 5)
desc_30 = expand_with_t5(best, 30)
sum_50 = expand_with_t5(best, 50)

print(Fore.CYAN + Style.BRIGHT + "Caption (5 words):", caption_5, "\n")
print(Fore.CYAN + Style.BRIGHT + "Description (≈30 words):", desc_30, "\n")
print(Fore.CYAN + Style.BRIGHT + "Summary (≈50 words):", sum_50)
