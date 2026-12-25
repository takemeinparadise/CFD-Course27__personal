from pathlib import Path
import argparse
import tempfile
from xml.sax.saxutils import escape

parser = argparse.ArgumentParser(description="Prepare a ParaView state for the local checkout")
parser.add_argument("state", type=Path, help="Relative or absolute path to a .pvsm file")
args = parser.parse_args()
root = Path(__file__).resolve().parent
source = args.state.resolve()
text = source.read_text(encoding="utf-8")
prefix = "results/task_lec12_3_9/recheck/"
absolute = escape((root / "recheck").as_posix()) + "/"
if prefix not in text:
    parser.error("No portable task 3.9 data paths found in the selected state")
text = text.replace(prefix, absolute)
with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".pvsm", prefix="transport_3_9_", delete=False) as output:
    output.write(text)
    print(output.name)