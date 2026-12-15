# Proof of concept using pymupdf4llm

from dataclasses import dataclass
from pathlib import Path
import json
import pymupdf
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from kokoro import KPipeline
import sounddevice as sd
from .config import ENABLE_TTS

@dataclass
class ExtractedBlock:
    kind: str # e.g. "title", "section-header", or "text"
    text: str
    page: int


class ExtractionModel:
    # full list of classes: https://pymupdf.readthedocs.io/en/latest/json-schema.html#box-object
    DEFAULT_CLASSES = frozenset({"title", "section-header", "text", "list-item"})

    def __init__(
        self,
        keep_classes: set[str] | frozenset[str] = DEFAULT_CLASSES,
        skip_superscripts: bool = True,
    ):
        self.keep_classes = set(keep_classes)
        self.skip_superscripts = skip_superscripts

    def _extract_box_text(self, box: dict) -> str:
        lines: list[str] = []
        for line in box.get("textlines") or []:
            parts: list[str] = []
            for span in line.get("spans") or []:
                # Bit 0 (1) in PyMuPDF span flags indicates superscript
                if self.skip_superscripts and (span.get("flags", 0) & 1):
                    continue
                parts.append(span.get("text", ""))
            line_text = " ".join(parts).strip()
            if line_text:
                lines.append(line_text)
        return " ".join(lines)

    def extract(self, pdf_path: str | Path) -> list[ExtractedBlock]:
        blocks: list[ExtractedBlock] = []

        with pymupdf.open(pdf_path) as doc:
            raw = doc.to_json() # type: ignore
            data = json.loads(raw) if isinstance(raw, str) else raw

            for page_idx, page in enumerate(data.get("pages", []), start=1):
                page_num = page.get("page_number", page_idx)
                for box in page.get("boxes", []):
                    box_class = box.get("boxclass")
                    if box_class not in self.keep_classes:
                        continue

                    text = self._extract_box_text(box)
                    if not text:
                        continue

                    print(f"{box_class}: {text}")

                    blocks.append(
                        ExtractedBlock(
                            kind=box_class,
                            text=text,
                            page=page_num,
                        )
                    )

        return blocks

class CitationModel:
    TRAILING_PUNCTUATION = set(".,;:!?")
    CLOSING_SYMBOLS = set(")]")

    def __init__(self, model_path: str, use_cuda: bool = True):
        if use_cuda and not torch.cuda.is_available():
            print("Cuda not used due to it not being available.")
            use_cuda = False
        self.device = "cuda" if use_cuda else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_path,
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def filter_text(self, text: str, threshold: float = 0.5, print_probs=False) -> str:
        if not text:
            return ""

        encoded = self.tokenizer(
            text,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        inputs = {k: v.to(self.device) for k, v in encoded.items()}

        logits = self.model(**inputs).logits[0]
        probabilities = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()

        if print_probs:
            tokens = self.tokenizer.convert_ids_to_tokens(encoded["input_ids"][0].tolist())
            token_width = max(map(len, tokens), default=0)
            for token, prob in zip(tokens, probabilities):
                print(f'"{token}"{" " * (token_width - len(token))} | {prob:.3f}')

        keep = [True] * len(text)
        for prob, (start, end) in zip(probabilities, offsets):
            if start == end:  # skip special tokens
                continue
            if prob >= threshold:
                keep[start:end] = [False] * (end - start)
                # re-add trailing punctuation after closing symbols (e.g. the period in [1].)
                if (end >= 2
                    and text[end-2] in self.CLOSING_SYMBOLS 
                    and text[end-1] in self.TRAILING_PUNCTUATION
                ):
                    keep[end-1] = True

        return "".join(ch for ch, k in zip(text, keep) if k)


class SpeechModel:
    def __init__(self):
        if not ENABLE_TTS:
            return
        self.pipeline = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M')

    def read_text(self, text, voice='af_heart', print_subtitles=False):
        if not ENABLE_TTS:
            return
        generator = self.pipeline(text, voice)
        for i, (gs, ps, audio) in enumerate(generator):
            if print_subtitles:
                print(gs)
            sd.play(audio, samplerate=24000)
            sd.wait()

def read_text(text, citation_model_path, threshold = 0.8):
    citationModel = CitationModel(citation_model_path)
    speechModel = SpeechModel()

    filtered = citationModel.filter_text(text, threshold, print_probs=True)
    print("FILTERED: ", filtered)
    speechModel.read_text(filtered)

def read_pdf(path_to_pdf: str, citation_model_path, threshold = 0.8):
    extractionModel = ExtractionModel()
    citationModel = CitationModel(citation_model_path)
    speechModel = SpeechModel()

    blocks = extractionModel.extract(path_to_pdf)

    for block in blocks:
        if block.kind == "section-header" and block.text.lower().startswith("references"):
            break

        if block.kind == "text":
            spoken_text = citationModel.filter_text(block.text, threshold=threshold)
        else:
            spoken_text = block.text

        speechModel.read_text(spoken_text, print_subtitles=True)