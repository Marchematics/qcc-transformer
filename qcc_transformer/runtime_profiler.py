"""QCC runtime tracing.

Unknown backend measurements remain None. In particular transfer_ms is not
zero unless a backend actually measures it.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class QCCRuntimeEvent:
    stage: str
    request_id: str
    context_length: int
    generated_tokens: int
    layer_id: int
    policy: str
    score_mode: str | None
    total_pages: int
    selected_pages: int
    summary_nodes_scored: int | None
    summary_nodes_expanded: int | None
    resident_tokens: int
    peak_resident_tokens: int
    page_faults: int
    cold_bytes_read: int | None
    summary_ms: float | None
    transfer_ms: float | None
    attention_ms: float | None
    total_ms: float | None
    certified: bool | None
    error_bound: float | None


class QCCRuntimeProfiler:
    def __init__(self):
        self.events = []

    def record(self, event: QCCRuntimeEvent):
        self.events.append(event)

    def dump(self, path: str):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([asdict(x) for x in self.events], indent=2))
