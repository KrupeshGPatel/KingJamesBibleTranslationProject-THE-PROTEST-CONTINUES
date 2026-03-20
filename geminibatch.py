import os
import time
from google import genai

# =========================
# CONFIG
# =========================

API_KEY = "XXXXXXX"

INPUT_FILE = "kjv_bible_clean.txt"

MODEL = "gemini-2.5-flash-lite"

CHUNK_SIZE = 9000
MAX_RETRIES = 5

client = genai.Client(api_key=API_KEY)

# =========================
# LANGUAGES
# =========================

LANGUAGES = [

"Albanian","Amharic","Armenian","Assamese","Aymara","Azerbaijani",
"Bambara","Basque","Belarusian","Bhojpuri","Bosnian","Bulgarian","Burmese",
"Catalan","Cebuano","Chichewa","Chinese (Simplified)","Chinese (Traditional)",
"Corsican","Croatian","Czech","Danish","Dhivehi","Dogri","Dutch","Esperanto",
"Estonian","Ewe","Filipino","Finnish","French","Frisian","Galician","Georgian",
"German","Greek","Guarani","Gujarati","Haitian Creole","Hausa","Hawaiian",
"Hebrew","Hmong","Hungarian","Icelandic","Igbo","Ilocano","Irish","Italian",
"Javanese","Kannada","Khmer","Kinyarwanda","Konkani","Krio","Kurdish (Kurmanji)",
"Kurdish (Sorani)","Kyrgyz","Lao","Latin","Latvian","Lingala","Lithuanian",
"Luganda","Luxembourgish","Macedonian","Maithili","Malagasy","Malayalam",
"Maltese","Maori","Marathi","Meitei (Manipuri)","Mizo","Nepali","Norwegian",
"Nyanja","Odia","Oromo","Pashto","Polish","Punjabi","Quechua","Romanian",
"Samoan","Sanskrit","Scots Gaelic","Sepedi","Serbian","Sesotho","Shona",
"Sindhi","Sinhala","Slovak","Slovenian","Somali","Sundanese","Swedish",
"Tajik","Tamil","Tatar","Telugu","Tigrinya","Tsonga","Turkmen","Twi",
"Ukrainian","Urdu","Uyghur","Welsh","Xhosa","Yiddish","Yoruba","Zulu"

]

# =========================
# LOAD BIBLE
# =========================

def load_bible():

    lines=[]

    with open(INPUT_FILE,"r",encoding="utf-8") as f:

        for line in f:

            line=line.strip()

            if not line:
                continue

            if ":" not in line:
                continue

            lines.append(line)

    print("Loaded verses:",len(lines))

    return lines


# =========================
# BUILD CHUNKS
# =========================

def build_chunks(lines):

    chunks=[]
    current=[]
    size=0

    for line in lines:

        size+=len(line)
        current.append(line)

        if size>CHUNK_SIZE:

            chunks.append(current)
            current=[]
            size=0

    if current:
        chunks.append(current)

    return chunks


# =========================
# NORMALIZE
# =========================

def normalize_reference(line):

    parts=line.split(" ",1)

    if len(parts)<2:
        return line

    ref,text=parts

    if ":" not in ref:
        return line

    chap,verse=ref.split(":")

    chap=''.join(filter(str.isdigit,chap))
    verse=''.join(filter(str.isdigit,verse))

    return f"{chap}:{verse} {text}"


# =========================
# AUTO FIX
# =========================

def attempt_auto_fix(source_lines,output_lines):

    fixed=[]
    out_index=0

    for src in source_lines:

        ref=src.split(" ",1)[0]

        if out_index < len(output_lines) and output_lines[out_index].startswith(ref):

            fixed.append(output_lines[out_index])
            out_index+=1

        else:

            fixed.append(f"{src.split(' ',1)[0]} - MISSING - {src.split(' ',1)[1]}")

    return fixed


# =========================
# VALIDATION
# =========================

def validate_chunk(source_lines,output_lines):

    if len(source_lines)!=len(output_lines):

        print("❌ Verse count mismatch")
        return False

    for i in range(len(source_lines)):

        src_ref=source_lines[i].split(" ",1)[0]
        out_ref=output_lines[i].split(" ",1)[0]

        if src_ref!=out_ref:

            print("❌ Verse mismatch")
            return False

    return True


# =========================
# TRANSLATE
# =========================

def translate_chunk(lines,language):

    text="\n".join(lines)

    prompt=f"""
Translate the following Bible verses into {language}.

STRICT RULES:

1 Keep English book names exactly
2 Keep verse numbers exactly
3 Use Western digits
4 One verse per line
5 Do not merge verses
6 Do not skip verses
7 No commentary
8 Translate EVERY verse FULLY
9 Do not stop early

{text}
"""

    response=client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text


# =========================
# SAVE
# =========================

def append_output(lines,file):

    with open(file,"a",encoding="utf-8") as f:

        for line in lines:
            f.write(line+"\n")


# =========================
# TRANSLATE LANGUAGE
# =========================

def translate_language(language,chunks):

    output_file=f"bible_{language.replace(' ','_').replace('(','').replace(')','')}.txt"

    log_file="translation_errors.log"

    print("\n====================")
    print("TRANSLATING:",language)
    print("====================")

    for i,chunk in enumerate(chunks):

        print(f"Chunk {i+1}/{len(chunks)}")

        retry=0

        while retry<MAX_RETRIES:

            try:

                result=translate_chunk(chunk,language)

                result_lines=[]

                for x in result.split("\n"):

                    x=x.strip()

                    if not x:
                        continue

                    if ":" not in x:
                        continue

                    result_lines.append(normalize_reference(x))

                if validate_chunk(chunk,result_lines):

                    append_output(result_lines,output_file)

                    print("✔ Saved")

                    break

                else:

                    print("⚠ Auto repair")

                    fixed=attempt_auto_fix(chunk,result_lines)

                    append_output(fixed,output_file)

                    print("✔ Repaired and saved")

                    break

            except Exception as e:

                retry+=1

                print("Error:",e)

                with open(log_file,"a") as log:
                    log.write(f"{language} chunk {i+1}: {e}\n")

                time.sleep(4)

        else:

            print("❌ Chunk failed permanently")


# =========================
# MAIN
# =========================

def main():

    lines=load_bible()

    chunks=build_chunks(lines)

    print("Total chunks:",len(chunks))

    for language in LANGUAGES:

        translate_language(language,chunks)

    print("\nAll translations complete")


if __name__=="__main__":
    main()