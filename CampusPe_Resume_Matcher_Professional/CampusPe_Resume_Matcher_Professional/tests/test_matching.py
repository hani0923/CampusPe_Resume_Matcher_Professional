import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from matching import extract_skills, extract_years, explain

def test_extract_skills():
    assert "python" in extract_skills("Python and SQL experience")

def test_extract_years():
    assert extract_years("Experience: 2 years") == 2.0

def test_explain():
    matched, missing = explain("Python, SQL", "Required Python, Excel")
    assert "python" in matched
    assert "excel" in missing
