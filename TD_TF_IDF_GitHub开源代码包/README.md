# TD-TF-IDF Geological Semantic Paragraph Classification

This repository contains the source code for the paper experiment on **Term-Density Enhanced TF-IDF (TD-TF-IDF)** for Chinese geological semantic paragraph classification.

The method keeps the character n-gram TF-IDF baseline unchanged and appends a lightweight term-density evidence channel learned only from the training set. The code focuses on the proposed TD-TF-IDF weighting and its integration with four traditional machine learning classifiers under the same train/test split, TF-IDF parameters, and classifier settings.

## Repository Structure

```text
.
├── src/
│   └── td_tfidf.py
├── data/
│   └── README.md
├── docs/
│   └── METHOD_AND_REPRODUCTION.md
├── requirements.txt
└── .gitignore
```

## Main Method

The main implementation is:

```bash
python src/td_tfidf.py
```

By default, the script expects data splits under:

```text
data/splits/
├── 1-9/
│   ├── 1-9_训练段落.csv
│   └── 1-9_测试段落.csv
├── 2-8/
│   ├── 2-8_训练段落.csv
│   └── 2-8_测试段落.csv
...
└── 9-1/
    ├── 9-1_训练段落.csv
    └── 9-1_测试段落.csv
```

The required CSV columns are:

- `label`: one of `地层`, `构造`, `岩浆岩`, `矿床`
- `paragraph_text`: paragraph text

Alternative text column names such as `text`, `text_preview`, `sec_text`, or `content` are also accepted.

## Paper-Style Reproduction Command

```bash
python src/td_tfidf.py ^
  --data-root data/splits ^
  --ratios 1-9,2-8,3-7,4-6,5-5,6-4,7-3,8-2,9-1 ^
  --classifiers PA_c075_avg,LinearSVM_c075,Ridge_a100,LR_c100 ^
  --mode-names TFIDF,JIEBA_score030 ^
  --top-k-per-class 1200 ^
  --min-df 2 ^
  --weight-formula logtf_cov ^
  --out-dir outputs/main_td_tfidf
```

In the code, `JIEBA_score030` corresponds to the paper setting **TD-TF-IDF uniform030**, i.e., the four category evidence scores are appended to the TF-IDF vector with a fixed weight of `0.30`.

## Data Availability

The repository does not include the original geological reports or the paragraph dataset. Please place the prepared, desensitized paragraph-level split files under `data/splits/`, or specify a custom path using `--data-root`.

## Outputs

Experiment outputs are written to `outputs/` by default. The output directory is ignored by Git to keep the repository source-only.
