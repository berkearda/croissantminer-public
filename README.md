# 🥐 CroissantMiner

Automated extraction of Croissant RAI metadata from machine-learning dataset papers using large language models.

[![Paper](https://img.shields.io/badge/paper-arXiv-red)](#) [![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-croissantminer-yellow)](https://huggingface.co/datasets/croissantminer/croissantminer) [![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20demo-Space-blue)](https://huggingface.co/spaces/bearda/croissantminer) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> Paper: [arxiv link forthcoming]

## Authors

Berke Arda (ETH Zurich), Mubashara Akhtar (AI Center, ETH Zurich), Ahmetcan Yavuz (ETH Zurich), Paul Gerry (ETH Zurich; CSAIL, MIT), Sebastian Lobentanzer (Helmholtz Zentrum München), Nobin Sarwar (University of Maryland Baltimore County), Joan Giner-Miguelez (Barcelona Supercomputing Center), Kongtao Chen (Google), Luyao Zhang (Duke Kunshan University), Mrinmaya Sachan (ETH Zurich).

## What is this

CroissantMiner is a benchmark and toolkit for populating the MLCommons [Croissant](https://github.com/mlcommons/croissant) schema (10 core fields + 20 Responsible AI fields) from the PDF of a dataset paper. The repository ships the extraction pipelines, the evaluation framework, and the scripts that build the gold annotation set from raw annotator spreadsheets.

## Key results

The benchmark covers 602 papers: 102 with human-validated gold annotations (9,595 ratings collected from a 22-annotator pipeline) and 500 with LLM-validated silver annotations. We evaluate 20 extraction systems including frontier LLMs, open-weight models, and four agentic architectures using a two-tier framework that combines rule-based scoring on enum-like fields with an LLM-judge ensemble on prose fields. Single-pass Claude Sonnet 4.6 with the canonical prompt is the strongest configuration at composite 0.704, and agentic architectures consistently underperform their single-pass counterparts, an effect that is most visible on long-form RAI fields that require integrating information across multiple sections of a paper.

## Installation

```bash
git clone https://github.com/berkearda/croissantminer-public.git
cd croissantminer-public
pip install -r requirements.txt
```

Create a `.env` file with the API keys you plan to use:

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GOOGLE_API_KEY=...
```

Self-hosted open-weight models (Llama 4 Scout, Qwen 3.6, Mistral Small 4) are served via [vLLM](https://github.com/vllm-project/vllm) 0.11.1 or newer.

## Quickstart

### 1. Single-pass extraction on the 102-paper benchmark

The batch runner submits all papers to a provider's batch API, fetches results, and writes one JSON per paper plus a `_summary.json` under `data/extractions/<system>/`.

```bash
# Submit the batch
python scripts/experiments/model_comparison/extract_all_models_batch.py submit \
    --model sonnet-4-6

# Fetch results once the batch is ready
python scripts/experiments/model_comparison/extract_all_models_batch.py fetch \
    --model sonnet-4-6
```

For a synchronous run, use the sister script:

```bash
python scripts/experiments/model_comparison/extract_all_models.py --model sonnet-4-6
```

### 2. ReAct agentic pipeline

The ReAct agent iterates over the schema with tool calls back into the PDF. Backbones and prompt variants are switchable via flags.

```bash
python scripts/run_react_agent.py \
    --split test \
    --backbone sonnet-4-6 \
    --prompt-variant v3
```

Two other agentic pipelines are included for comparison: `scripts/agentic_v2.py` (specialist agents per field group) and `scripts/agentic_lev.py` (long-context evidence vetting).

### 3. Building gold + IAA from raw annotator spreadsheets

If you want to reproduce the annotation pipeline from raw inputs (the spreadsheet inputs are not redistributed; the released parquets on Hugging Face are the canonical source), run:

```bash
# Phase A: ingest Excel files into ratings.parquet
python scripts/annotations/load_excels.py --inputs-dir <path/to/excel/folder>

# Phase B: derive gold + inter-annotator agreement (Krippendorff alpha,
# Gwet AC1, pairwise) with bootstrap 95% CIs
python scripts/annotations/build_gold_iaa.py --register-file <path/to/registration.xlsx>
```

Outputs land in `data/annotations/`: `ratings.parquet` (per-rater rows), `gold.parquet` (per-cell gold), `iaa.parquet` (per-field agreement statistics).

## Benchmark at a glance

| | |
|---|---|
| Papers | 602 total (102 gold, 500 silver) |
| Schema | Croissant 1.1: 10 core (`sc:` / `cr:`) + 20 RAI (`rai:`) |
| Gold cells | 3,060 (102 papers x 30 fields) |
| Ratings | 9,595 from a 22-annotator pipeline |
| Systems evaluated | 20 (16 main-table + 4 agentic architectures) |
| Best system | Claude Sonnet 4.6 single-pass, composite 0.704 |
| Evaluation | Tier 1 rule-based (10 fields) + Tier 2 LLM-judge ensemble (20 fields) |

## Repository structure

```
croissantminer-public/
├── croissantminer/                  # core package (extractor, evaluator, react_agent)
├── scripts/
│   ├── experiments/model_comparison/  # single-pass + batch extraction runners
│   ├── run_react_agent.py             # ReAct agentic pipeline
│   ├── agentic_v2.py                  # specialist-agent pipeline
│   ├── agentic_lev.py                 # long-context evidence-vetting pipeline
│   ├── annotations/                   # Excel to parquet ETL, gold + IAA build
│   ├── multi_agents/                  # multi-agent specialist variant
│   └── baselines/                     # HF card + keyword baselines
├── evaluation/                      # two-tier scorer, judge ensemble, audit tools
├── hf_space/                        # Gradio demo source (mirrored on HF Spaces)
├── validation/                      # extraction + data-integrity checks
└── config.py                        # canonical SYSTEM_PROMPT, model registry
```

## Reproducing the paper results

The released gold and silver annotations are hosted on Hugging Face:

- Dataset: https://huggingface.co/datasets/croissantminer/croissantminer
- Live demo: https://huggingface.co/spaces/bearda/croissantminer

A typical reproduction workflow is:

1. Download `gold.parquet`, `iaa.parquet`, and the silver split from the HF dataset into `data/annotations/`.
2. Re-run extraction for the systems of interest via the batch runner (step 1 of the quickstart).
3. Run `python evaluation/evaluate_all.py` to produce per-system Tier 1 + Tier 2 scores, bootstrap CIs, and McNemar pairwise comparisons against the gold parquet.

The canonical extraction prompt is `SYSTEM_PROMPT` in `config.py`; its sha256 prefix is stamped into every output's `_meta` block for provenance.

## Citation

```bibtex
@article{arda2026croissantminer,
  title   = {CroissantMiner: Automated Extraction and Validation of Croissant Metadata for ML Datasets},
  author  = {Arda, Berke and Akhtar, Mubashara and Yavuz, Ahmetcan and Gerry, Paul and Lobentanzer, Sebastian and Sarwar, Nobin and Giner-Miguelez, Joan and Chen, Kongtao and Zhang, Luyao and Sachan, Mrinmaya},
  year    = {2026},
  journal = {arXiv preprint arXiv:[arxiv id forthcoming]},
  url     = {https://arxiv.org/abs/[arxiv id forthcoming]}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).

## Acknowledgements

We thank the 22 annotators whose ratings form the gold benchmark, and the ETH Zurich LRE group for institutional support. The benchmark builds on the MLCommons Croissant schema and the broader RAI metadata community.

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=berkearda/croissantminer-public&type=Date)](https://www.star-history.com/#berkearda/croissantminer-public&Date)

---

<div align="center">

  **⭐ If you find this repository useful, please consider starring it! ⭐**
  
  [![GitHub stars](https://img.shields.io/github/stars/berkearda/croissantminer-public?style=social)](https://github.com/berkearda/croissantminer-public)
  [![GitHub forks](https://img.shields.io/github/forks/berkearda/croissantminer-public?style=social)](https://github.com/berkearda/croissantminer-public)

</div>
