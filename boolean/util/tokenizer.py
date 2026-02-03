from typing import List
import re

def whitespace_tokenizer(data: str) -> List[str]:
    return re.split(r'(\s+)', data)
