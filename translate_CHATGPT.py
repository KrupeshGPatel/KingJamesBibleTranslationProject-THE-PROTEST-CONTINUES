import os
import time
from openai import OpenAI

# =========================
# CONFIG
# =========================

API_KEY="XXXXXXXXXXXXXXXXXXXX"


INPUT_FILE = "kjv_bible_clean.txt"
OUTPUT_FILE = "bible_Arabic.txt"

LANGUAGE = "Arabic"

CHUNK_SIZE = 10000
MAX_RETRIES = 5

client = OpenAI(api_key=API_KEY)

# =========================
# LOAD VERSES
# =========================

def load_bible():

    lines = []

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
# CHUNK BUILDER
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
# NORMALIZE NUMBERS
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

        if out_index<len(output_lines) and output_lines[out_index].startswith(ref):

            fixed.append(output_lines[out_index])
            out_index+=1

        else:

            fixed.append(f"{ref} MISSING")

    return fixed


# =========================
# VALIDATION
# =========================

def validate_chunk(source_lines,output_lines):

    if len(source_lines)!=len(output_lines):

        print("\n❌ Verse count mismatch")
        print("Expected:",len(source_lines))
        print("Got:",len(output_lines))

        return False

    for i in range(len(source_lines)):

        src_ref=source_lines[i].split(" ",1)[0]
        out_ref=output_lines[i].split(" ",1)[0]

        if src_ref!=out_ref:

            print("\n❌ Verse mismatch at line",i)
            print("Expected:",src_ref)
            print("Got:",out_ref)

            return False

    return True


# =========================
# TRANSLATE
# =========================

def translate_chunk(lines):

    text="\n".join(lines)

    prompt=f"""
Translate the following Bible verses into {LANGUAGE}.

STRICT RULES:

1. Keep English book names exactly (Genesis, Exodus, etc.)
2. Keep verse numbers exactly
3. Use Western digits for verse numbers (1:1)
4. One verse per line
5. Do not merge verses
6. Do not skip verses
7. No commentary
8. No explanations
9. Use common Christian names for God and Jesus

{text}
"""

    r=client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return r.output_text


# =========================
# SAVE OUTPUT
# =========================

def append_output(lines):

    with open(OUTPUT_FILE,"a",encoding="utf-8") as f:

        for line in lines:
            f.write(line+"\n")


# =========================
# MAIN
# =========================

def main():

    lines=load_bible()

    chunks=build_chunks(lines)

    print("Chunks remaining:",len(chunks))

    for i,chunk in enumerate(chunks):

        print(f"\nChunk {i+1} / {len(chunks)}")

        retry=0

        while retry<MAX_RETRIES:

            result=translate_chunk(chunk)

            result_lines=[normalize_reference(x.strip()) for x in result.split("\n") if x.strip()]

            if validate_chunk(chunk,result_lines):

                append_output(result_lines)

                print("✔ Saved")

                break

            else:

                print("⚠ Fix failed attempt",retry+1)

                fixed=attempt_auto_fix(chunk,result_lines)

                if len(fixed)==len(chunk):

                    append_output(fixed)

                    print("✔ Auto repaired and saved")

                    break

                retry+=1
                time.sleep(2)

        else:

            print("❌ Chunk failed permanently")
            print("⚠ Skipping chunk and continuing")


    print("\nTranslation complete")


if __name__=="__main__":
    main()