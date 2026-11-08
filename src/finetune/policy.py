"""Read postings with the pipeline's own classify prompts, the ones Haiku's labels were read under.

The two lane templates, the description limit, and the internship answer names come from the pipeline's
`enrichment.classify` on its own interpreter, the way the export reads the fingerprints, and the run refuses when the
pipeline's fingerprints differ from the manifest's, since the labels then answer another prompt. Each answer's first
JSON object goes to the pipeline's `parse_response` in a process kept open for the run, so the answer is read by the
parse the pipeline reads Haiku with, its years guard and the three internship answers included.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from evaluate.report import Row

__all__ = ["PolicyPrompt"]

PROMPTS_CODE = (
    "import json; from enrichment import classify as c;"
    "print(json.dumps({'full_time': c.PROMPT_TEMPLATE, 'internship': c.INTERNSHIP_PROMPT_TEMPLATE,"
    "'max_description': c.MAX_DESCRIPTION, 'answers': c.INTERNSHIP_ANSWERS,"
    "'fingerprints': {'full_time': c.classify_fingerprint(), 'internship': c.internship_fingerprint()}}))"
)
PARSE_CODE = (
    "import json, sys; from enrichment.classify import parse_response\n"
    "for line in sys.stdin:\n"
    "    asked = json.loads(line)\n"
    "    read = parse_response(asked['text'], asked['internship'])\n"
    "    print(json.dumps(None if read is None else [read.is_entry_level, read.years]), flush=True)\n"
)


class PolicyPrompt:
    """The pipeline's lane prompts and parse, with the answer keys the ranking score is read at."""

    max_tokens = 128

    def __init__(self, pipeline: Path, manifest: Path) -> None:
        python = str(pipeline / ".venv" / "bin" / "python")
        env = {**os.environ, "PYTHONPATH": str(pipeline / "src")}
        result = subprocess.run([python, "-c", PROMPTS_CODE], capture_output=True, text=True, check=True, env=env)
        found = json.loads(result.stdout)
        expected = json.loads(manifest.read_text())["fingerprints"]
        if found["fingerprints"] != expected:
            raise SystemExit(f"the pipeline's prompts are {found['fingerprints']}, the labels' are {expected}")
        self.templates = {"full_time": found["full_time"], "internship": found["internship"]}
        self.max_description = found["max_description"]
        self.lane_keys = {"full_time": ('"is_entry_level":',),
                          "internship": tuple(f'"{name}":' for name in found["answers"])}
        self.parser = subprocess.Popen([python, "-c", PARSE_CODE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       text=True, env=env)

    def prompt(self, row: Row) -> str:
        description = row["description"][:self.max_description]
        return self.templates[row["lane"]].format(title=row["title"], description=description)

    def keys(self, row: Row) -> tuple[str, ...]:
        return self.lane_keys[row["lane"]]

    def parse(self, text: str, row: Row) -> tuple[bool, int | None] | None:
        """Return the pipeline's verdict and floor for the answer's first JSON object, or None when it has none."""
        start = text.find("{")
        end = text.find("}", start)
        if start == -1 or end == -1:
            return None
        asked = {"text": text[start:end + 1], "internship": row["lane"] == "internship"}
        assert self.parser.stdin is not None and self.parser.stdout is not None
        self.parser.stdin.write(json.dumps(asked) + "\n")
        self.parser.stdin.flush()
        read = json.loads(self.parser.stdout.readline())
        if read is None:
            return None
        return read[0], read[1]

    def close(self) -> None:
        assert self.parser.stdin is not None
        self.parser.stdin.close()
        self.parser.wait()
