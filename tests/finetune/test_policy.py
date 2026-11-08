import json
import sys

import pytest

from finetune.policy import PolicyPrompt

CLASSIFY = '''
from types import SimpleNamespace
import json
PROMPT_TEMPLATE = "full-time {title}: {description}"
INTERNSHIP_PROMPT_TEMPLATE = "internship {title}: {description}"
MAX_DESCRIPTION = 4
INTERNSHIP_ANSWERS = ("is_internship", "is_target_work")
def classify_fingerprint(): return "ft"
def internship_fingerprint(): return "in"
def parse_response(text, internship=False):
    data = json.loads(text)
    if internship:
        return SimpleNamespace(is_entry_level=all(data.values()), years=None)
    if not isinstance(data.get("is_entry_level"), bool):
        return None
    return SimpleNamespace(is_entry_level=data["is_entry_level"], years=data.get("years_experience_required"))
'''
FULL_TIME = {"job_url": "u", "lane": "full_time", "title": "Data Engineer", "description": "three years"}
INTERNSHIP = {**FULL_TIME, "lane": "internship"}


def pipeline(tmp_path, fingerprints):
    (tmp_path / "src" / "enrichment").mkdir(parents=True)
    (tmp_path / "src" / "enrichment" / "__init__.py").write_text("")
    (tmp_path / "src" / "enrichment" / "classify.py").write_text(CLASSIFY)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").symlink_to(sys.executable)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"fingerprints": fingerprints}))
    return tmp_path, manifest


def test_the_prompts_and_the_parse_are_the_pipelines(tmp_path):
    policy = PolicyPrompt(*pipeline(tmp_path, {"full_time": "ft", "internship": "in"}))
    assert policy.prompt(FULL_TIME) == "full-time Data Engineer: thre"
    assert policy.keys(INTERNSHIP) == ('"is_internship":', '"is_target_work":')
    assert policy.parse('```json\n{"is_entry_level": true, "years_experience_required": 3}\n```', FULL_TIME) == (True, 3)
    assert policy.parse('{"is_internship": true, "is_target_work": false}', INTERNSHIP) == (False, None)
    assert policy.parse('{"confidence": 0.9}', FULL_TIME) is None
    assert policy.parse("in reach", FULL_TIME) is None
    policy.close()


def test_prompts_the_labels_were_not_read_under_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="the labels'"):
        PolicyPrompt(*pipeline(tmp_path, {"full_time": "old", "internship": "in"}))
