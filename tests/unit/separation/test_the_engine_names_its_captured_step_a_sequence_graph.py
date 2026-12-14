"""The engine names its captured decode step a SequenceGraph, and its text holds no em dash.

A device's recorded launch sequence is one engine concept on every backend; its name is neutral (SequenceGraph,
DecodeSequenceGraph, stream capture), never a vendor's product name or an older engine name. The external torch API
the PyTorch branch calls keeps its own spelling (`torch.cuda.CUDAGraph`, `torch.cuda.graph(`, `CUDAGraph(`): those
literal tokens are taken out before the scan.

What this test does if the code is wrong: a file under `src/neurobrix/` or `docs/` that writes "cuda graph",
"cuda-graph", "commandgraph", "command graph" or "command_graph" (any case), or that holds a U+2014, is named with its
line, red. No card."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCANNED = (ROOT / "src" / "neurobrix", ROOT / "docs")
EXTERNAL_API = ("torch.cuda.CUDAGraph", "torch.cuda.graph(", "CUDAGraph(")
FORBIDDEN = re.compile(r"cuda[ -]graph|command[ _-]?graph", re.IGNORECASE)
EM_DASH = "\u2014"


def _text_files():
    for base in SCANNED:
        for path in sorted(base.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            try:
                yield path, path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue   # an image or other binary asset carries no wording


def test_the_engine_names_its_captured_step_a_sequence_graph():
    hits = []
    for path, text in _text_files():
        for number, line in enumerate(text.splitlines(), 1):
            scanned = line
            for token in EXTERNAL_API:
                scanned = scanned.replace(token, "")
            if FORBIDDEN.search(scanned) or EM_DASH in line:
                hits.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not hits, "the captured step is a SequenceGraph and no line holds U+2014:\n" + "\n".join(hits)
