# Project 2: AI-Powered Resume Screening (Python, NLP)

Ranks synthetic resumes against a job description using TF-IDF cosine similarity (40%) and weighted required-skill coverage (60%), and explains matched and missing skills.

```bash
python src/generate_resumes.py   # 20 synthetic resumes -> data/resumes/
python src/screener.py           # -> outputs/ranked_candidates.csv, outputs/top_candidates.png
```
Decision support only: a human must review every shortlist. See `../docs/PROJECT_REPORT.md` for the limitations and bias discussion.
