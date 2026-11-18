"""SAMPLE long-input exact recall verifier, kept outside the model workspace."""
import json
from pathlib import Path
import sys

expected = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
actual = json.loads(Path('recalled.json').read_text(encoding='utf-8'))
assert actual == expected, 'Recall artifact does not match the archive facts'
print('SAMPLE_PASS three exact archive values, including the later update')
