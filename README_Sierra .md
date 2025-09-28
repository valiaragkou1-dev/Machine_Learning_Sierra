# CV & Cover Letter Generator — Skill to Job Matching

A Python-based toolkit for automatically generating **CVs and Cover Letters** tailored to job descriptions.  
It cleans and encodes ESCO skills, fine-tunes embeddings, matches skills with job postings
and renders a professional single-page CV and cover letter (English & Greek supported).  
Designed for researchers, job seekers, and developers who want an end-to-end, open-source solution.


End‑to‑end toolkit that:
1. Cleans **ESCO skills**  
2. Builds **training pairs** and optionally **fine‑tunes** `all-MiniLM-L6-v2`  
3. Encodes data to **embeddings** and evaluates retrieval  
4. Scrapes **job descriptions** 
5. Matches **CV ↔ Jobs**  
6. Renders a clean, single‑page **A4 CV (PDF)** — LLM‑free by default

Works with English **and** Greek headings/dates. Optimized for GitHub **Codespaces** / Jupyter.

---

## 1) Install dependencies

In a notebook **Markdown** or **Terminal** cell (Jupyter: prefer `%pip …`):

```bash
%pip install --upgrade torch sentence-transformers transformers "accelerate>=0.26.0"
%pip install pandas numpy matplotlib datasets
# optional helpers:
%pip install pypdf2 pymupdf  # PDF → text
%pip install playwright       # if you will scrape jobs (see notes below)
```

> If prompted, **Restart Kernel** after installs.

---

## 2) Data you’ll need

Place these files in the workspace root (same folder as the notebooks):

- `skills_en.csv` — ESCO skills (columns: `preferredLabel`, `altLabels`, `description`)
- `CV.pdf` **or** `cv.txt` — draft CV content

---

## Workflow

### A. Clean ESCO & Build Training Pairs

```python
import pandas as pd
import re

# --- Combine ESCO fields ---
skills_df = pd.read_csv("skills_en.csv")[["preferredLabel","altLabels","description"]]
skills_df["text"] = (
    skills_df["preferredLabel"].fillna("") + ". " +
    skills_df["altLabels"].fillna("")   + ". " +
    skills_df["description"].fillna("")
)

def cleaning(s:str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s

skills_df["clean_text"] = skills_df["text"].apply(cleaning)
skills_df = skills_df[skills_df["clean_text"].str.len() > 15]
skills_df.to_csv("esco_cleaned_skills.csv", index=False)

# --- Build training pairs (label ↔ cleaned description) ---
SRC, OUT, MIN_DESC_LEN = "esco_cleaned_skills.csv", "train_pairs.csv", 20
df = pd.read_csv(SRC).fillna("")

rows = []
for _, r in df.iterrows():
    label = r["preferredLabel"].strip()
    desc  = r["clean_text"].strip()
    if len(desc) < MIN_DESC_LEN or not label:
        continue
    rows.append({"a_text": label, "b_text": desc})
    if r.get("altLabels","").strip():
        alts = [a.strip() for a in r["altLabels"].replace(";", ",").split(",") if a.strip()]
        for alt in alts:
            if alt.lower() != label.lower():
                rows.append({"a_text": alt, "b_text": desc})

pd.DataFrame(rows).drop_duplicates().to_csv(OUT, index=False)
print("Wrote:", OUT)
```

---

### B. Fine‑tune `all-MiniLM-L6-v2`

```python
import os, torch, pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

BASE_ID  = "sentence-transformers/all-MiniLM-L6-v2"
BASE_DIR = Path("models") / "all-MiniLM-L6-v2"
FT_DIR   = Path("models") / "all-MiniLM-L6-v2-ft"
os.makedirs(BASE_DIR, exist_ok=True); os.makedirs(FT_DIR, exist_ok=True)

# Load or cache the base model
if not BASE_DIR.exists():
    SentenceTransformer(BASE_ID).save(str(BASE_DIR))
model = SentenceTransformer(str(BASE_DIR))

# Load pairs
pairs = pd.read_csv("train_pairs.csv")
train_examples = [InputExample(texts=[str(a), str(b)])
                  for a,b in zip(pairs["a_text"], pairs["b_text"])
                  if str(a).strip() and str(b).strip()]
loader = DataLoader(train_examples, shuffle=True, batch_size=32)
loss_fn = losses.MultipleNegativesRankingLoss(model)

# Training (small for Codespaces)
epochs = 1; warmup = int(0.1 * len(loader) * epochs)
model.fit(train_objectives=[(loader, loss_fn)],
          epochs=epochs,
          warmup_steps=warmup,
          optimizer_params={"lr": 2e-5},
          output_path=str(FT_DIR),
          show_progress_bar=True)

print("Fine-tuned model saved to:", FT_DIR)
```

---

### C. Encode ESCO (or any texts) to Embeddings

```python
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_DIR = "models/all-MiniLM-L6-v2-ft"  # or "models/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_DIR)

df = pd.read_csv("esco_cleaned_skills.csv")
texts = df["clean_text"].astype(str).tolist()

emb = model.encode(texts, batch_size=64, convert_to_numpy=True,
                   show_progress_bar=True, normalize_embeddings=False).astype("float32")
np.save("skills_embeddings.npy", emb)
print("Saved:", "skills_embeddings.npy")
```

---

### D. Evaluate Retrieval (simple metrics)

```python
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

def embed_norm(model, texts, bs=128):
    v = model.encode(texts, convert_to_numpy=True, batch_size=bs, show_progress_bar=False).astype("float32")
    v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    return v

def recall_at_k(VQ, VC, k=10):
    sims = VQ @ VC.T
    hits = (np.argmax(sims, axis=1) == np.arange(sims.shape[0])).sum()
    return hits / sims.shape[0]

texts = pd.read_csv("esco_cleaned_skills.csv")["clean_text"].astype(str).tolist()
subset = min(200, len(texts))
model  = SentenceTransformer("models/all-MiniLM-L6-v2")  # or FT dir
Q = embed_norm(model, texts[:subset]); C = embed_norm(model, texts)
print("Identity Recall@10:", recall_at_k(Q, C, k=10))
```

---

### E. Scrape Jobs → `jobs_with_descriptions.csv`

LinkedIn and other job boards may block scraping. Prefer your own dataset or manual export. If you still need automation, use **Playwright (async)**:

```bash
%pip install playwright
# After install, in a Terminal (not always allowed in Codespaces):
# playwright install --with-deps chromium
```

If Playwright cannot install browsers in your environment, **fallback**: keep a `jobs.csv` with at least:  
`job_url, title, company, location, date_posted` and add a column `scraped_description` manually or via a different machine.

---

### F. Load CV Text

```python
# Option A: text file
cv_text = open("cv.txt","r",encoding="utf-8").read()

# Option B: quick PDF → text
from PyPDF2 import PdfReader
r = PdfReader("MyCV.pdf")
cv_text = "\n".join(page.extract_text() or "" for page in r.pages)
```

---

### G. Generate the CV (LLM‑free)

Use the provided **CV Generator (generic)** functions (`extract_contact_line`, `find_name_by_email_local`, `split_sections`, `parse_experience`, `parse_education`, `get_cv_skills`, `build_summary`, `render_cv_pdf`, `build_cv_pdf_from_inputs`).

```python
res = build_cv_pdf_from_inputs("CV.pdf")
print("Created:", "CV.pdf", "for:", res["candidate_name"])
```

Output: **CV.pdf** in single-page A4 layout.

---
### H. Generate the CV (LLM-tailored)

Uses **local Mistral-7B-Instruct (GGUF)** to rewrite bullets, condense roles, and select skills most relevant to the Top-1 job.

```python
# Ensure models/mistral-7b-instruct-v0.1.Q4_K_M.gguf is available
res = build_cv_pdf_from_inputs()
print("Created:", "CV_2.pdf", "for:", res["candidate_name"])
print("Tailored to:", res["job_title"], "@", res["company_name"])
```

Output: **CV_2.pdf** — A4 layout, role-specific bullets, JD-aligned skills.

---

### I. Generate the Cover Letter (LLM)

Builds a compact prompt with **candidate name**, **top JD-aligned skills**, and **2–3 strongest achievements**, then calls local **Mistral-7B-Instruct**.

```python
from llm_utils import call_llm_chain

prompt = f'''
Write a concise professional cover letter for {res["candidate_name"]}
applying to the role "{res["job_title"]}" at {res["company_name"]}.
Highlight top skills: {", ".join(res["skills_used"][:8])}.
Keep it one page, formal but engaging.
'''

cover_letter = call_llm_chain(prompt, max_new=300)

with open("CoverLetter.txt", "w") as f:
    f.write(cover_letter)

print("CoverLetter.txt created for:", res["candidate_name"])
```

Output: **CoverLetter.txt** (or render as PDF if preferred).



## Common Issues & Fixes

- **`ImportError: accelerate>=0.26.0`**  
  → `"%pip install --upgrade transformers 'accelerate>=0.26.0'"` and restart kernel.

- **Kernel crash during fine‑tuning**  
  → reduce `batch_size` to 16/8, keep `epochs=1`, ensure small dataset.

- **Selenium/Playwright errors in Codespaces**  
  → Browser deps may be blocked. Prefer CSV input or run scraping locally.

- **`NameError: X is not defined`**  
  → Ensure required imports/cells are executed in order.

- **Greek dates not normalized**  
  → Keep ranges like `Ιουλ 2022 - Σεπτ 2023` or `Οκτ 2021 – Present` (supported tokens).

---

## License

MIT — free to use/modify.
