#!/usr/bin/env python3
"""draft_vocab.py: rank token ids by frequency in the model's own outputs, for a pruned MTP draft vocabulary.

generate (host, stdlib): python3 tools/draft_vocab.py generate --output .local/draft-corpus.json
rank (inside the image, needs transformers): python3 /t/draft_vocab.py rank CORPUS MODEL_DIR OUT_IDS [SIZE]
The prompts deliberately differ from bench_suite's so coverage is measured on held-out workloads there.
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import sys

TOPICS = ("a sorting algorithm in Rust", "the causes of the First World War", "how vaccines train the immune system",
          "a SQL query that finds duplicate rows", "the plot of a mystery novel set in Lisbon",
          "solving a quadratic equation step by step", "how TCP congestion control works",
          "a bash script that rotates log files", "the water cycle for a ten-year-old",
          "comparing Python asyncio and threads", "a recipe for vegetable soup", "the history of the Roman aqueducts",
          "a React component with a search box", "probability of rolling two sixes", "how a jet engine produces thrust",
          "writing a polite complaint letter")
FORMS = ("Explain {t}.", "Write {t}, with comments.", "Give a detailed answer about {t}.", "Summarize {t} briefly.")


def generate(output):
    sys.path.insert(0, 'tools')
    from bench_chat import GENERATION, normalize_base_url
    from urllib import request
    base = normalize_base_url('http://127.0.0.1:18421/v1')
    prompts = [f.format(t=t) for t in TOPICS for f in FORMS]

    def one(prompt):
        body = {**GENERATION, 'model': 'qwen3.8-flash-next', 'max_tokens': 1024,
                'messages': [{'role': 'user', 'content': prompt}]}
        req = request.Request(base + '/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        msg = json.load(request.urlopen(req, timeout=600))['choices'][0]['message']
        return (msg.get('reasoning_content') or msg.get('reasoning') or '') + (msg.get('content') or '')

    with ThreadPoolExecutor(8) as pool:
        texts = list(pool.map(one, prompts))
    with open(output, 'w') as f:
        json.dump(texts, f)
    print(len(texts), 'texts', sum(map(len, texts)), 'chars')


def rank(corpus, model_dir, out_ids, size=32768):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    texts = json.load(open(corpus))
    holdout = collections.Counter()
    for text in texts[::4]:
        holdout.update(tok.encode(text, add_special_tokens=False))
    counts = collections.Counter()
    for i, text in enumerate(texts):
        if i % 4:
            counts.update(tok.encode(text, add_special_tokens=False))
    total = sum(counts.values())
    ids = [i for i, _ in counts.most_common(size)]
    seen = set(ids)
    ids += [i for i in range(len(tok)) if i not in seen][:size - len(ids)]  # fill with low (frequent BPE) ids
    ids = sorted(set(ids) | set(tok.all_special_ids))
    covered = sum(counts[i] for i in ids)
    with open(out_ids, 'w') as f:
        json.dump(ids, f)
    print(json.dumps({'corpus_tokens': total, 'distinct': len(counts), 'ids': len(ids),
                      'coverage': covered / total, 'vocab': len(tok),
                      'holdout_coverage': sum(holdout[i] for i in ids) / sum(holdout.values())}))


if __name__ == '__main__':
    if sys.argv[1] == 'generate':
        generate(sys.argv[3])
    else:
        rank(sys.argv[2], sys.argv[3], sys.argv[4], *(int(a) for a in sys.argv[5:6]))
