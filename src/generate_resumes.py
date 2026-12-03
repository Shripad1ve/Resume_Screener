"""Create 20 SYNTHETIC resumes with varying skill sets (no real personal data)."""
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "resumes"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

CORE = ["SQL", "Python", "pandas", "Power BI", "Excel", "statistics", "machine learning",
        "scikit-learn", "data visualization", "ETL", "AWS", "Azure", "communication", "Tableau"]
OTHER = ["Java", "C++", "React", "Photoshop", "HTML", "CSS", "Docker", "Linux", "Embedded C", "MATLAB", "Verilog"]
TITLES = ["Data Analyst Intern", "Business Analyst Intern", "Software Intern", "Research Assistant", "Electronics Intern"]

for i in range(1, 21):
    k_core = int(rng.integers(1, 11))
    skills = list(rng.choice(CORE, k_core, replace=False)) + list(rng.choice(OTHER, int(rng.integers(1, 5)), replace=False))
    rng.shuffle(skills)
    title = rng.choice(TITLES)
    text = (f"Candidate {i:02d}\nObjective: Final-year B.Tech student seeking a graduate role.\n"
            f"Experience: {title}. Worked on projects involving {', '.join(skills[:3])}.\n"
            f"Skills: {', '.join(skills)}.\n"
            f"Projects: Built an end-to-end project using {skills[-1]} and {skills[0]}; presented findings to stakeholders.\n")
    (OUT / f"candidate_{i:02d}.txt").write_text(text)
print("Wrote 20 synthetic resumes to", OUT)
