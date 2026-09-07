#!/usr/bin/env python3
"""
Find vocab tokens that are whole words, by detokenizing every token id (the
same way embd_probe.py's print_top_tokens/print_tokenized do) and checking
membership in a system dictionary file (/usr/share/dict/american-english by
default).

A token counts as a "whole word" if, after stripping the BPE word-initial
leading-space marker (see embd_probe.py's --cosine note: " cat" vs "cat"),
its text matches a dictionary entry exactly (case-sensitive, since the
dictionary itself carries meaningful case for proper nouns/acronyms).

Usage:
    python3 find_whole_words.py --model ./model.gguf
    python3 find_whole_words.py --model ./model.gguf --dict /usr/share/dict/words --ignore-case
"""
import argparse
import sys

from llama_cpp import Llama


def load_dictionary(path: str, ignore_case: bool) -> set[str]:
    words = set()
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.strip()
            if not w:
                continue
            words.add(w.lower() if ignore_case else w)
    return words


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to the .gguf model file")
    ap.add_argument("--dict", default="/usr/share/dict/american-english", help="dictionary file, one word per line")
    ap.add_argument("--ignore-case", action="store_true", help="case-insensitive dictionary match")
    ap.add_argument("--n-ctx", type=int, default=2048)
    args = ap.parse_args()

    dictionary = load_dictionary(args.dict, args.ignore_case)
    print(f"Loaded {len(dictionary)} dictionary entries from {args.dict}", file=sys.stderr)

    llm = Llama(model_path=args.model, n_ctx=args.n_ctx, n_gpu_layers=0, verbose=False)
    n_vocab = llm.n_vocab()

    whole_word_tokens = []
    for tid in range(n_vocab):
        text = llm.detokenize([tid], special=True).decode("utf-8", errors="replace")
        # BPE word-initial marker: a leading literal space (see embd_probe.py's
        # --cosine note) or, on some tokenizers, U+2581 LOWER ONE EIGHTH BLOCK.
        candidate = text.lstrip(" ▁")
        if not candidate:
            continue
        key = candidate.lower() if args.ignore_case else candidate
        if key in dictionary:
            whole_word_tokens.append((tid, text))

    print(f"\n{len(whole_word_tokens)} / {n_vocab} tokens are whole words:\n")
    for tid, text in whole_word_tokens:
        print(f"  id={tid:<8} {text!r}")


if __name__ == "__main__":
    main()
