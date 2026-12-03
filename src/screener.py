"""Resume screening: TF-IDF cosine similarity + skill-coverage score -> ranked shortlist."""
import re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs"; OUT.mkdir(exist_ok=True)

# Required skills (taken from the job description) and their weights
REQUIRED = {"sql": 3, "python": 3, "pandas": 2, "power bi": 3, "excel": 2, "statistics": 2,
            "machine learning": 2, "scikit-learn": 1, "data visualization": 2,
            "aws": 1, "azure": 1, "etl": 1, "communication": 1}
W_TEXT, W_SKILL = 0.4, 0.6          # blend weights (documented in the report)

def clean(t: str) -> str:
    return re.sub(r"[^a-z0-9+#\- ]", " ", t.lower())

jd = clean((BASE / "data/job_description.txt").read_text())
files = sorted((BASE / "data/resumes").glob("*.txt"))
raw = [f.read_text() for f in files]
docs = [clean(t) for t in raw]

# 1) Text similarity: TF-IDF (uni+bi-grams) and cosine similarity vs. the JD
vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
X = vec.fit_transform([jd] + docs)
text_sim = cosine_similarity(X[0], X[1:]).ravel()

# 2) Weighted skill coverage and missing skills (explainability)
def skills_found(doc):
    return {s for s in REQUIRED if re.search(rf"\b{re.escape(s)}\b", doc)}
total_w = sum(REQUIRED.values())
rows = []
for f, d, ts in zip(files, docs, text_sim):
    found = skills_found(d)
    cov = sum(REQUIRED[s] for s in found) / total_w
    rows.append({"candidate": f.stem, "text_similarity": round(ts, 3), "skill_coverage": round(cov, 3),
                 "matched": ", ".join(sorted(found)), "missing": ", ".join(sorted(set(REQUIRED) - found))})
df = pd.DataFrame(rows)
# normalise text similarity to 0-1 so the two components are comparable
df["text_norm"] = df.text_similarity / df.text_similarity.max()
df["final_score"] = (W_TEXT * df.text_norm + W_SKILL * df.skill_coverage).round(3)
df = df.sort_values("final_score", ascending=False).reset_index(drop=True)
df["rank"] = df.index + 1
df.drop(columns="text_norm").to_csv(OUT / "ranked_candidates.csv", index=False)
print(df[["rank", "candidate", "final_score", "skill_coverage", "text_similarity"]].head(10).to_string(index=False))

# 3) Sanity evaluation: agreement of TF-IDF-only ranking with the skills-only ranking
rho, _ = spearmanr(df.text_similarity, df.skill_coverage)
print(f"\nSpearman correlation (text vs skill score): {rho:.2f}")
top5_skill = set(df.nlargest(5, "skill_coverage").candidate)
top5_final = set(df.head(5).candidate)
print(f"Top-5 overlap (final vs skills-only): {len(top5_skill & top5_final)}/5")

# 4) Chart
top = df.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(top.candidate, top.final_score, color="#264653")
ax.set_xlabel("Final match score"); ax.set_title("Top 10 candidates for the Data & Analytics role (synthetic)")
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT / "top_candidates.png", dpi=150)
print("Saved outputs to", OUT)
