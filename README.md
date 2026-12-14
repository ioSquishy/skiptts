# Development Requirements
## Dependencies
- [UV](https://docs.astral.sh/uv/) to sync Python libraries
- [espeak-ng](https://github.com/espeak-ng/espeak-ng/releases) for Kokoro TTS Engine

## Hardware Specs
- GPU (preferred) or CPU that supports CUDA
- Hardware supports BF16 or FP16 (Otherwise, you might run into OOM Issue with 12GB VRAM on expensive models.)
- 12GB GPU Memory
- 140GB Storage (without S2ORC Downloaded. The original full S2ORC dataset is 300+ GB.)

# Using this Program

## SkipTTS Test Paragraphs
Some curated snippets to test the model with:
- Smith et al. noted that the incidence of NIFTP ranges from 13.6% to 25% of PTC cases in Western countries [1]. However, in Asian countries, incidence of NIFTP is between 0% to 4.7% [3,4]. This large difference in incidence has not been explained. Incidence of NIFTP in tumors diagnosed as PTC has been previously reported [1-4, 6, 7], but those in the tumors diagnosed as FA have not been investigated.
- When the current graph G (the memory) is modified, we perform an update step based on the message passing framework Gilmer et al. (2017) to update vertex representations. The graph propagation (update) step in DeepGG is kept equivalent to DGMG. Two propagation rounds ν rounds of gated recurrent units are used and vertex embeddings are updated as illustrated in (Li et al., 2018, figure 2).
- We use a cross-entropy loss on f sκ and f c δ and minimize the joint negative log-likelihood with stochastic gradient descent. The learning rate is η = 0.0001, we use ν epochs = 8 number of epochs, ν rounds = 2 rounds of propagations and ν nv_max = 150 as a hard threshold for generating a maximum number of vertices and stopping the generative process.
- lAA production in bacteria Nine out of ten bacteria (88%) in cultivars Kustaa, Kymppi and Hjan Pokko of the 1990 harvest were previously shown to produce lAA (Tuomi et al. 1994, 1995). Bacterial counts in the 1991 and 1992 harvests further support this assumption, since the counts in all samples were higher than the lowest ones found in the 1990 harvests (Fig. 1). As a consequence, bacterial lAA production would fall within the limits estimated for the crop of 1990.
- According to Teah's (2019) research, roughly 90% of international students in Malaysia are financially supported by their parents. Malaysia is an appealing destination for these students due to its lower cost of education and living expenses. According to Migin et al. (2015), Malaysia is one of the most affordable education and living expenditures compared to other study destination countries.
- This research continues on from a number of research studies conducted by Murano (2005Murano ( , 2003Murano ( , 2002aMurano ( , 2002bMurano ( , 2001aMurano ( , 2001b) ) aiming to eventually solve the issues of effectiveness and user satisfaction of anthropomorphic feedback at the user interface. 
- Preference optimization and off-policy guidance. DPO (Rafailov et al., 2023) gives the standard preference-optimization objective, while SWAG (Pei et al., 2024) adapts preference learning to storytelling. CrPO (Ismayilzada et al., 2025) studies preference optimization for creative writing and DivPO (Lanchantin et al., 2025) adds an explicit diversity objective. LUFFY (Yan et al., 2025) uses off-policy guidance for reasoning RL, while RePO (Li et al., 2025) reuses earlier policy outputs during optimization. G2RPO-A (Guo et al., 2025b) adds adaptive guidance inside group relative policy optimization, and BREAD (Zhang et al., 2025) branches from expert anchors to connect SFT and RL.

# Dataset
## Original Schema
To download the original dataset, you need an API Key from [Semantic Scholar](https://www.semanticscholar.org/product/api#api-key). Put that API key in a `.env` file matching [.env.example](.env.example).
 - openaccessinfo:
   - externalIds: IDs of this paper in different catalogs
   - license: License information from Unpaywall, linked by DOI or PubMed Central ID
   - url: URL to the paper, if available
   - status: Open-access status of the paper, if available
   - disclaimer: Human readable description of the copyright status of the paper
 - title
 - authors
 - body:
   - text: Full body text as a single string
   - annotations: Annotated spans of the full body text
 - bibliography:
   - text: Full body text as a single string
   - annotations: Annotated spans of the full body text

## Derived Schema
Dataset Link: [ioSquishy/s2orc-inline-citation-mask](https://huggingface.co/datasets/ioSquishy/s2orc-inline-citation-mask)
- text: text strings containing paragraphs from body.text
- is_citation: corresponding array of 1 or 0 with 1 meaning the token is part of a citation

## Usage Policy
Contains information from [S2ORC](https://github.com/allenai/s2orc) which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1.0/).
As such, this projects dataset is also made available under [ODC-By 1.0]((https://opendatacommons.org/licenses/by/1.0/)).

# Citations & References
## Dataset
* **[The Semantic Scholar Open Data Platform](https://arxiv.org/abs/2301.10140)**  
  Kinney, R. *et al.* (2023). arXiv. [DOI: 10.48550/ARXIV.2301.10140](https://doi.org/10.48550/ARXIV.2301.10140)

* **[S2ORC: The Semantic Scholar Open Research Corpus](https://www.aclweb.org/anthology/2020.acl-main.447/)**  
  Lo, K., Wang, L. L., Neumann, M., Kinney, R., & Weld, D. (2020). *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 4969–4983. [DOI: 10.18653/v1/2020.acl-main.447](https://doi.org/10.18653/v1/2020.acl-main.447)

## AI Usage
- Lines 8-44 of download_s2orc.py were partially generated by Gemini
- Lines 62-67 of selection.py were partially generated by Gemini
- Lines 19-34 of preprocess.py were partially generated by Gemini
- Lines 12-44 of training.py were partially generated by Gemini
- Lines 92-115 of training.py were partially generated by Gemini
- Lines 13-74 of skiptts.py were partially generated by Gemini
- Lines 16-127 of skiptts.py were partially generated by Gemini


## Useful References
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter0/1)
- [Hugging Face Token Classification Tutorial](https://huggingface.co/learn/llm-course/chapter7/2)