import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# =========================
# CONFIG
# =========================

MODEL_NAME = "facebook/nllb-200-distilled-600M"

INPUT_FILE = "kjv_bible_clean2.txt"

BATCH_SIZE = 64      # bigger batch = faster on CPU
MAX_LENGTH = 256

# =========================
# LANGUAGE CODES
# =========================

LANGUAGES = {


"Pashto":"pus_Arab",
"Persian":"pes_Arab",
"Polish":"pol_Latn",
"Portuguese":"por_Latn",
"Punjabi":"pan_Guru",
"Quechua":"quy_Latn",
"Romanian":"ron_Latn",
"Russian":"rus_Cyrl",
"Samoan":"smo_Latn",
"Serbian":"srp_Cyrl",
"Shona":"sna_Latn",
"Sindhi":"snd_Arab",
"Sinhala":"sin_Sinh",
"Slovak":"slk_Latn",
"Slovenian":"slv_Latn",
"Somali":"som_Latn",
"Spanish":"spa_Latn",
"Sundanese":"sun_Latn",
"Swahili":"swh_Latn",
"Swedish":"swe_Latn",
"Tajik":"tgk_Cyrl",
"Tamil":"tam_Taml",
"Tatar":"tat_Cyrl",
"Telugu":"tel_Telu",
"Tigrinya":"tir_Ethi",
"Turkish":"tur_Latn",
"Turkmen":"tuk_Latn",
"Ukrainian":"ukr_Cyrl",
"Urdu":"urd_Arab",
"Uyghur":"uig_Arab",
"Welsh":"cym_Latn",
"Wolof":"wol_Latn",
"Xhosa":"xho_Latn",
"Yoruba":"yor_Latn",
"Zulu":"zul_Latn"

}

# =========================
# LOAD MODEL
# =========================

print("Loading NLLB model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

device = torch.device("cpu")

model.to(device)
model.eval()

# =========================
# LOAD BIBLE
# =========================

def load_bible():

    verses=[]

    with open(INPUT_FILE,"r",encoding="utf-8") as f:

        for line in f:

            line=line.strip()

            if not line:
                continue

            ref,text=line.split(" ",1)

            verses.append((ref,text))

    print("Loaded verses:",len(verses))

    return verses

# =========================
# TRANSLATE BATCH
# =========================

def translate_batch(texts, lang_code):

    with torch.inference_mode():

        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(device)

        # Convert language code to token id
        lang_token = tokenizer.convert_tokens_to_ids(lang_code)

        outputs = model.generate(
            **inputs,
            forced_bos_token_id=lang_token,
            max_length=MAX_LENGTH
        )

        return tokenizer.batch_decode(outputs, skip_special_tokens=True)

# =========================
# TRANSLATE LANGUAGE
# =========================

def translate_language(language,lang_code,verses):

    print("\n====================")
    print("Translating:",language)
    print("====================")

    output_file=f"bible_{language.replace(' ','_')}.txt"

    start=0

    if os.path.exists(output_file):

        with open(output_file,"r",encoding="utf-8") as f:
            start=len(f.readlines())

    print("Resuming at verse:",start)

    with open(output_file,"a",encoding="utf-8") as out:

        refs=[]
        texts=[]

        for i in range(start,len(verses)):

            ref,text=verses[i]

            refs.append(ref)
            texts.append(text)

            if len(texts)==BATCH_SIZE:

                translated=translate_batch(texts,lang_code)

                for r,t in zip(refs,translated):
                    out.write(f"{r} {t}\n")

                refs=[]
                texts=[]

                print("Verse",i)

        if texts:

            translated=translate_batch(texts,lang_code)

            for r,t in zip(refs,translated):
                out.write(f"{r} {t}\n")

# =========================
# MAIN
# =========================

def main():

    verses=load_bible()

    for language,code in LANGUAGES.items():

        translate_language(language,code,verses)

    print("\nALL LANGUAGES COMPLETE")

# =========================

if __name__=="__main__":
    main()