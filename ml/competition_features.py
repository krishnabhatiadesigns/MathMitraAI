from __future__ import annotations

from collections.abc import Mapping


def build_model_text(row: Mapping[str, str]) -> str:
    return (
        f"grade {row.get('grade', '')} "
        f"topic {row.get('topic_name', '')} "
        f"question {row.get('question_text', '')} "
        f"student work {row.get('transcription_steps', '')}"
    )
