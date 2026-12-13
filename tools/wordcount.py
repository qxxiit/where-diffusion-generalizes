"""Count the words a reviewer would count in index.html (limit: 1,200, references excluded).

    python3 tools/wordcount.py            # from the repo root

Counts headings, paragraphs and figure captions. Text drawn by the figures' JavaScript
(control labels, legends, readouts) is not in the HTML and is not counted.
TODO placeholder blocks are counted too, so the number only gets smaller as you replace them.
"""
import re, sys, subprocess, json
from html.parser import HTMLParser

SKIP_TAGS = {'script', 'style', 'head'}

class Counter(HTMLParser):
    def __init__(self):
        super().__init__(); self.stack = []; self.parts = []
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        skip = tag in SKIP_TAGS or a.get('id') == 'references'
        if tag in ('br', 'img', 'meta', 'link', 'input'): return
        self.stack.append(skip)
    def handle_endtag(self, tag):
        if tag in ('br', 'img', 'meta', 'link', 'input'): return
        if self.stack: self.stack.pop()
    def handle_data(self, data):
        if not any(self.stack): self.parts.append(data)

def words(text):
    text = re.sub(r'\$\$.*?\$\$', ' MATH ', text, flags=re.S)   # a display equation counts as one word
    text = re.sub(r'\$[^$]+\$', ' MATH ', text)
    text = re.sub(r'\\\((.*?)\\\)', ' MATH ', text, flags=re.S)       # inline \( ... \) counts as one word
    return [w for w in re.split(r'\s+', text) if re.search(r'[A-Za-z0-9가-힣]', w)]

html = open('index.html', encoding='utf-8').read()
c = Counter(); c.feed(html)
prose = words(' '.join(c.parts))
print(f'prose (incl. headings, captions, TODO blocks): {len(prose)} words')
print('limit: 1200 (references excluded)')
