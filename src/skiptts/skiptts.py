# Proof of concept using pymupdf4llm

import pymupdf4llm
from kokoro import KPipeline
import sounddevice as sd

# def parse_and_read(file_path):
#     # md = parse_doc(file_path)
#     # print(md)

# def parse_doc_to_json(file_path):
#     json = pymupdf4llm.to_j

def read_text(text):
    pipeline = KPipeline(lang_code='a')
    generator = pipeline(text, voice='af_heart')
    for i, (gs, ps, audio) in enumerate(generator):
        print(gs)
        sd.play(audio, samplerate=24000)
        sd.wait()