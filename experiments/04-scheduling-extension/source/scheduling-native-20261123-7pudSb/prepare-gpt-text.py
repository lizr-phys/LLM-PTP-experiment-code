"""Form a matched GPT-2 teacher-forced task from disjoint literary text windows."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np

# OpenAI GPT-2 byte encoding and BPE ranks. The corpus is first folded to ASCII,
# where the Unicode letter and number classes reduce to these two ASCII ranges.
PRETOKEN = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^ \t\n\r\f\vA-Za-z0-9]+|\s+(?!\S)|\s+")
FOLD = str.maketrans({"’":"'", "‘":"'", "“":'"', "”":'"', "—":"-", "–":"-", "…":"...", "\u00a0":" "})


def byte_alphabet():
    safe = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    mapping = {item:chr(item) for item in safe}
    mapping.update({item:chr(256+order) for order,item in
                    enumerate(code for code in range(256) if code not in mapping)})
    return mapping


class Encoder:
    def __init__(self, weights):
        self.alphabet = byte_alphabet()
        self.token_to_id = json.loads((weights / "vocab.json").read_text())
        self.id_to_token = {value:key for key,value in self.token_to_id.items()}
        lines = (weights / "merges.txt").read_text(encoding="utf8").splitlines()
        self.ranks = {tuple(text.split()):j for j,text in enumerate(lines[1:]) if text}

    @lru_cache(maxsize=8000)
    def merge(self, text):
        pieces = tuple(self.alphabet[code] for code in text.encode("ascii"))
        while len(pieces) > 1:
            neighbors = set(zip(pieces, pieces[1:]))
            pair = min(neighbors, key=lambda item: self.ranks.get(item, float("inf")))
            if pair not in self.ranks:
                break
            new_pieces = []
            index = 0
            while index < len(pieces):
                if pieces[index:index+2] == pair:
                    new_pieces.append(pair[0]+pair[1])
                    index += 2
                else:
                    new_pieces.append(pieces[index])
                    index += 1
            pieces = tuple(new_pieces)
        return tuple(self.token_to_id[piece] for piece in pieces)

    def encode(self, text):
        return [code for match in PRETOKEN.finditer(text) for code in self.merge(match.group())]

    def decode(self, ids):
        table = {glyph:byte for byte,glyph in self.alphabet.items()}
        return bytes(table[glyph] for i in ids for glyph in self.id_to_token[i]).decode("ascii")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def normalized_text(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin1")
    corpus = re.search(r"^\*{3}\s*START OF[^\n]*\n(.*?)^\*{3}\s*END OF", text,
                       flags=re.IGNORECASE|re.MULTILINE|re.DOTALL)
    if not corpus:
        raise ValueError(f"Source lacks explicit archive boundaries: {path}")
    plain = corpus.group(1).replace("\r\n","\n").translate(FOLD)
    return unicodedata.normalize("NFKD", plain).encode("ascii", "ignore").decode("ascii")


def main(weights, out):
    enc = Encoder(weights)
    if enc.encode("Hello, world!") != [15496, 11, 995, 0]:
        raise ValueError("BPE sanity check failed")
    sources = dict(line.split(maxsplit=1) for line in
                   (out/"source-urls.txt").read_text().splitlines())
    seed = 88303
    rng = np.random.default_rng(seed)
    size = 512
    examples = []
    receipts = []
    for book,url in sources.items():
        source = out/f"pg{book}.txt"
        clean = normalized_text(source)
        tokens = enc.encode(clean)
        if enc.decode(tokens) != clean or len(tokens) < size*12:
            raise ValueError(f"Book {book} does not round-trip or is too short")
        windows = []
        # Four disjoint strata per book. Skip archive/contents material near the edges.
        region = len(tokens)//6
        for part in range(1,5):
            start = int(rng.integers(region*part,region*(part+1)-size))
            piece = tokens[start:start+size]
            if len(piece) != size:
                raise ValueError("Could not supply all matched positions")
            examples.append(piece)
            windows.append([start,start+size])
        receipts.append(dict(book=book, source=url, sha256=sha(source), encoded_tokens=len(tokens),
                             windows=windows))
    data = np.array(examples,dtype=np.int32)
    if data.shape != (16,size) or len({tuple(row) for row in data}) != len(data):
        raise ValueError("Expected 16 distinct 512-token examples")
    with (out/"fixed-inputs.npy").open("xb") as stream:
        np.save(stream,data)
    meta = dict(status="passed", scheme="GPT-2 original byte BPE over ASCII-normalized text",
                book_sources=receipts, seed=seed, batch=16, prefill_len=479,
                output_steps=32, token_file_sha256=sha(out/"fixed-inputs.npy"),
                full_token_array_sha256=hashlib.sha256(memoryview(data).cast("B")).hexdigest(),
                weights_vocabulary_sha256=sha(weights/"vocab.json"),
                weights_merges_sha256=sha(weights/"merges.txt"),
                scope="Fixed-input full-shape offline scoring, with the next recorded token as label")
    with (out/"inputs.json").open("x") as stream:
        json.dump(meta,stream,indent=2)
        stream.write("\n")
    print(meta["token_file_sha256"],data.shape, len(receipts))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

