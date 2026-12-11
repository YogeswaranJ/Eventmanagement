"""Package final submission ZIP strictly following Page 8 & Page 13 structure rules."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, OUTPUT_DIR, REPORTS_DIR, SAMPLE_DATA_DIR


def build_submission_zip(student_id: str = "StudentID", student_name: str = "YourName") -> Path:
    """
    Create AgentAI-057_{StudentID}_{YourName}.zip containing ONLY:
      - Report PDF
      - Source_Code/ folder (Python files, requirements.txt, .env.example, README.md, sample_data/, models/, output/, logs/)
      - requirements.txt
    No extra root folders (no Screenshots/, no Video/, no .venv/).
    """
    report_pdf = REPORTS_DIR / f"AgentAI-057_{student_id}_{student_name}_Project_Report.pdf"
    if not report_pdf.exists():
        raise FileNotFoundError(f"Report PDF not found: {report_pdf}")

    zip_path = ROOT / f"AgentAI-057_{student_id}_{student_name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Root items: Report PDF + requirements.txt
        zf.write(report_pdf, arcname=report_pdf.name)
        zf.write(ROOT / "requirements.txt", arcname="requirements.txt")

        # 2. Source_Code/ top-level files
        for fname in ["app.py", "README.md", "requirements.txt", ".env.example"]:
            fpath = ROOT / fname
            if fpath.exists():
                zf.write(fpath, arcname=f"Source_Code/{fname}")

        # 3. Source_Code/ Python packages & tests
        for folder in ["src", "scripts", "tests"]:
            for pyf in (ROOT / folder).rglob("*.py"):
                if "__pycache__" in pyf.parts:
                    continue
                zf.write(pyf, arcname=f"Source_Code/{pyf.relative_to(ROOT).as_posix()}")

        # 4. Source_Code/sample_data/ & Source_Code/models/
        for csvf in SAMPLE_DATA_DIR.glob("*.csv"):
            zf.write(csvf, arcname=f"Source_Code/sample_data/{csvf.name}")
        for mfile in MODELS_DIR.glob("*.joblib"):
            zf.write(mfile, arcname=f"Source_Code/models/{mfile.name}")

        # 5. Source_Code/output/ (non-badge/non-huge CSVs + GenAI artifacts) & Source_Code/logs/
        for out_item in OUTPUT_DIR.rglob("*"):
            if out_item.is_file():
                rel = out_item.relative_to(ROOT).as_posix()
                # Keep deliverable lightweight by excluding large intermediate checkins/noshow CSVs if >2MB
                if out_item.suffix == ".csv" and out_item.stat().st_size > 2_000_000:
                    continue
                zf.write(out_item, arcname=f"Source_Code/{rel}")

        for logf in (ROOT / "logs").glob("*.csv"):
            zf.write(logf, arcname=f"Source_Code/logs/{logf.name}")

    print(f"Created submission archive: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")
    return zip_path


if __name__ == "__main__":
    sid = sys.argv[1] if len(sys.argv) > 1 else "StudentID"
    sname = sys.argv[2] if len(sys.argv) > 2 else "YourName"
    build_submission_zip(sid, sname)

