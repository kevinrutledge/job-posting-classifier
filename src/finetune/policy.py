"""Load the labeling pipeline's classify prompts and response parser across its virtualenv.

Verifies that the pipeline's prompt fingerprints match the frozen dataset
manifest before formatting prompts or parsing generated JSON through the
pipeline's own ``enrichment.classify.parse_response`` subprocess.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import TracebackType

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
    """Pipeline lane prompts, score token keys, and persistent ``parse_response`` subprocess."""

    # Policy prompt answers include extra fields (and three internship booleans) beyond the compact chat format.
    max_tokens = 128

    def __init__(self, pipeline: Path, manifest: Path) -> None:
        python = str(pipeline / ".venv" / "bin" / "python")
        env = {**os.environ, "PYTHONPATH": str(pipeline / "src")}
        result = subprocess.run([python, "-c", PROMPTS_CODE], capture_output=True, text=True, check=True, env=env)
        found = json.loads(result.stdout)
        expected = json.loads(manifest.read_text())["fingerprints"]
        if found["fingerprints"] != expected:
            raise SystemExit(f"the pipeline's prompts are {found['fingerprints']}, the labels' are {expected}")

        self.templates: dict[str, str] = {
            "full_time": found["full_time"],
            "internship": found["internship"],
        }
        self.max_description: int = int(found["max_description"])
        self.lane_keys: dict[str, tuple[str, ...]] = {
            "full_time": ('"is_entry_level":',),
            "internship": tuple(f'"{name}":' for name in found["answers"]),
        }
        self.parser = subprocess.Popen(
            [python, "-c", PARSE_CODE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )

    def __enter__(self) -> PolicyPrompt:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def prompt(self, row: Row) -> str:
        """Format ``row`` with the pipeline template for its lane."""
        description = row["description"][: self.max_description]
        return self.templates[row["lane"]].format(title=row["title"], description=description)

    def keys(self, row: Row) -> tuple[str, ...]:
        """Return the JSON boolean keys whose token probabilities form the ranking score."""
        return self.lane_keys[row["lane"]]

    def parse(self, text: str, row: Row) -> tuple[bool, int | None] | None:
        """Parse the first JSON object in ``text`` via the pipeline's ``parse_response``, or return ``None``."""
        start = text.find("{")
        end = text.find("}", start)
        if start == -1 or end == -1:
            return None
        asked = {"text": text[start : end + 1], "internship": row["lane"] == "internship"}
        if self.parser.stdin is None or self.parser.stdout is None:
            raise RuntimeError("PolicyPrompt parser pipes are closed")
        self.parser.stdin.write(json.dumps(asked) + "\n")
        self.parser.stdin.flush()
        parsed = json.loads(self.parser.stdout.readline())
        if parsed is None:
            return None
        return bool(parsed[0]), parsed[1]

    def close(self) -> None:
        """Close the persistent parser subprocess."""
        if self.parser.stdin is not None and not self.parser.stdin.closed:
            self.parser.stdin.close()
        self.parser.wait()
