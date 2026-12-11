# Proof of concept using pymupdf4llm

from dataclasses import dataclass
from pathlib import Path
import json
import pymupdf
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from kokoro import KPipeline
import sounddevice as sd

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
        self.pipeline = KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M')

    def read_text(self, text, voice='af_heart', print_subtitles=False):
        generator = self.pipeline(text, voice)
        for i, (gs, ps, audio) in enumerate(generator):
            if print_subtitles:
                print(gs)
            sd.play(audio, samplerate=24000)
            sd.wait()

def test_citation_model():
    citationModel = CitationModel("./models/ettin-32m-1m-citations")
    speechModel = SpeechModel()

    sample = [
        "Smith et al. noted that the incidence of NIFTP ranges from 13.6% to 25% of PTC cases in Western countries [1]. However, in Asian countries, incidence of NIFTP is between 0% to 4.7% [3,4]. This large difference in incidence has not been explained. Incidence of NIFTP in tumors diagnosed as PTC has been previously reported [1-4, 6, 7], but those in the tumors diagnosed as FA have not been investigated.",
        "When the current graph G (the memory) is modified, we perform an update step based on the message passing framework Gilmer et al. (2017) to update vertex representations. The graph propagation (update) step in DeepGG is kept equivalent to DGMG. Two propagation rounds ν rounds of gated recurrent units are used and vertex embeddings are updated as illustrated in (Li et al., 2018, figure 2).",
        "We use a cross-entropy loss on f sκ and f c δ and minimize the joint negative log-likelihood with stochastic gradient descent. The learning rate is η = 0.0001, we use ν epochs = 8 number of epochs, ν rounds = 2 rounds of propagations and ν nv_max = 150 as a hard threshold for generating a maximum number of vertices and stopping the generative process.",
        "lAA production in bacteria Nine out of ten bacteria (88%) in cultivars Kustaa, Kymppi and Hjan Pokko of the 1990 harvest were previously shown to produce lAA (Tuomi et al. 1994, 1995). Bacterial counts in the 1991 and 1992 harvests further support this assumption, since the counts in all samples were higher than the lowest ones found in the 1990 harvests (Fig. 1). As a consequence, bacterial lAA production would fall within the limits estimated for the crop of 1990.",
        "The model reached an F1 score of 0.9682 (Arthur, 2026).",
        "According to Teah's (2019) research, roughly 90% of international students in Malaysia are financially supported by their parents. Malaysia is an appealing destination for these students due to its lower cost of education and living expenses. According to Migin et al. (2015), Malaysia is one of the most affordable education and living expenditures compared to other study destination countries.",
        "This research continues on from a number of research studies conducted by Murano (2005Murano ( , 2003Murano ( , 2002aMurano ( , 2002bMurano ( , 2001aMurano ( , 2001b) ) aiming to eventually solve the issues of effectiveness and user satisfaction of anthropomorphic feedback at the user interface. ",
        "Preference optimization and off-policy guidance. DPO (Rafailov et al., 2023) gives the standard preference-optimization objective, while SWAG (Pei et al., 2024) adapts preference learning to storytelling. CrPO (Ismayilzada et al., 2025) studies preference optimization for creative writing and DivPO (Lanchantin et al., 2025) adds an explicit diversity objective. LUFFY (Yan et al., 2025) uses off-policy guidance for reasoning RL, while RePO (Li et al., 2025) reuses earlier policy outputs during optimization. G2RPO-A (Guo et al., 2025b) adds adaptive guidance inside group relative policy optimization, and BREAD (Zhang et al., 2025) branches from expert anchors to connect SFT and RL.",
    ][4]
    filtered = citationModel.filter_text(sample, threshold=0.6, print_probs=True)
    print("FILTERED: ", filtered)
    speechModel.read_text(filtered)

def read_pdf(path_to_pdf: str):
    extractionModel = ExtractionModel()
    citationModel = CitationModel("./models/ettin-32m-1m-citations")
    speechModel = SpeechModel()

    blocks = extractionModel.extract(path_to_pdf)

    for block in blocks:
        if block.kind == "section-header" and block.text.lower().startswith("references"):
            break

        if block.kind == "text":
            spoken_text = citationModel.filter_text(block.text)
        else:
            spoken_text = block.text

        speechModel.read_text(spoken_text, print_subtitles=True)