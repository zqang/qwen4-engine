"""Tokenizer goldens (PLAN.md 4.1, 4.5), CPU only: llama.cpp b13171's own tokenizer (refdump --mode tok, vocabulary only)
over (1) ~5 MB of mixed text in documents of <= 4 KB: wikitext, the machine repo's Rust code and docs, and seeded fuzz
across scripts, digits, punctuation, whitespace, contractions, emoji and special-token strings; (2) a sweep of every
assigned code point of ref/spec/src/unicode-data.cpp (plus every 97th unassigned one) in 7 contexts.
Writes data/golden/tok-{mixed,sweep}.docs.bin ([u32 len][UTF-8]...) and .ids.bin / .special.ids.bin ([i32 n][ids]...).
Run on alvin-desktop from the project folder:  python -I -X utf8 tools/tok_goldens.py
"""
import glob
import os
import random
import re
import struct
import subprocess

MODEL = "C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
WIKI = "C:/Users/alvin/dev-runs/qwen4-llama/data/wikitext-2-raw/wiki.train.raw"
OUT = os.path.join("data", "golden")


def code_points():
    src = open(os.path.join("ref", "spec", "src", "unicode-data.cpp"), encoding="utf-8").read()
    body = src[src.index("unicode_ranges_flags"):src.index("};", src.index("unicode_ranges_flags"))]
    ranges = [(int(a, 16), int(f, 16)) for a, f in re.findall(r"\{0x([0-9A-Fa-f]+), 0x([0-9A-Fa-f]+)\}", body)]
    ranges.append((0x110000, 0))
    cps = []
    for (a, f), (b, _) in zip(ranges, ranges[1:]):
        for cp in range(a, b):
            if 0xD800 <= cp <= 0xDFFF:
                continue
            if not (f & 0x0001) or cp % 97 == 0:  # assigned, or a sample of the undefined ones
                cps.append(cp)
    return cps


def sweep_docs():
    docs = []
    for cp in code_points():
        c = chr(cp)
        docs += [c, " " + c, "a" + c + "b", "1" + c + "2", c + c + "!", "'" + c + " x", "\n" + c + " \n"]
    return docs


SCRIPTS = {
    "latin": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZéèêëçñüößøåæœÉÀÇ",
    "cyrillic": "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЖЗИЙ",
    "greek": "αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΩ",
    "cjk": "的一是不了人我在有他这中大来上国个到说们为子和你地出道也时年得就那要下以生会自着去之过家学对可她里后小么心多天而能好都然没日于起还发成事只作当想看文无开手十用主行方又如前所本见经头面公同三已老从动两长",
    "kana": "あいうえおかきくけこさしすせそたちつてとなにぬねのアイウエオカキクケコサシスセソーッ",
    "hangul": "가나다라마바사아자차카타파하한국어대한민국서울",
    "arabic": "ابتثجحخدذرزسشصضطظعغفقكلمنهوي",
    "hebrew": "אבגדהוזחטיכלמנסעפצקרשת",
    "devanagari": "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहािीुूेैोौंः्",
    "thai": "กขคงจฉชซญดตถทธนบปผพฟภมยรลวศษสหอฮะาำิีึืุูเแโใไ่้๊๋",
    "digits": "0123456789٠١٢٣٤٥٦٧٨٩०१२३४५६७८९０１２３４５６７８９",
    "punct": "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~«»“”‘’…–—·•※、。，．！？：；（）【】《》",
    "emoji": ["😀", "👍", "👍🏽", "❤️", "🇸🇬", "👨‍👩‍👧‍👦", "🧑🏻‍💻", "✅", "🔥", "🙏🏿", "1️⃣", "🏳️‍🌈"],
    "combining": ["e\u0301", "a\u0308", "n\u0303", "o\u0302\u0323", "\u0915\u094d\u0937", "z\u0335\u0321\u0322"],
    "space": [" ", "  ", "   ", "\t", "\n", "\r\n", "\n\n", " \n", "\u00a0", "\u3000", "\u2009", "\u200b", "\ufeff"],
    "special": ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                "<|vision_start|>", "<|fim_prefix|>", "<|im_start", "im_end|>"],
    "contract": ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'RE", "'Ve", "'LL", "'D", "n't", "'x"],
}


def fuzz_doc(rng, n_chars):
    out = []
    while sum(map(len, out)) < n_chars:
        kind = rng.choice(list(SCRIPTS))
        pool = SCRIPTS[kind]
        if isinstance(pool, str):
            k = rng.choice([1, 1, 2, 3, 5, 8, 13])
            if kind == "digits":
                k = rng.choice([1, 2, 3, 4, 5, 7, 12])
            out.append("".join(rng.choice(pool) for _ in range(k)))
        else:
            out.append(rng.choice(pool))
        if rng.random() < 0.5:
            out.append(rng.choice(SCRIPTS["space"]) if rng.random() < 0.3 else " ")
    return "".join(out)


def chunks(text, size=4000):
    out, cur = [], ""
    for para in text.split("\n"):
        if len(cur) + len(para) + 1 > size and cur:
            out.append(cur)
            cur = ""
        cur += para + "\n"
        while len(cur) > size:
            out.append(cur[:size])
            cur = cur[size:]
    if cur:
        out.append(cur)
    return out


def mixed_docs():
    docs = chunks(open(WIKI, encoding="utf-8").read()[:2_000_000])
    for p in sorted(glob.glob(os.path.join("data", "corpora", "machine", "**", "*.*"), recursive=True)):
        if p.endswith((".rs", ".md", ".toml")):
            docs += chunks(open(p, encoding="utf-8", errors="replace").read())
    rng = random.Random(4242)
    while sum(len(d.encode()) for d in docs) < 5_300_000:
        docs.append(fuzz_doc(rng, rng.choice([20, 80, 300, 1500, 4000])))
    return docs


def write_docs(path, docs):
    with open(path, "wb") as f:
        for d in docs:
            b = d.encode("utf-8")
            f.write(struct.pack("<I", len(b)) + b)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, docs in (("mixed", mixed_docs()), ("sweep", sweep_docs())):
        dp = os.path.join(OUT, f"tok-{name}.docs.bin")
        write_docs(dp, docs)
        print(f"{name}: {len(docs)} documents, {os.path.getsize(dp) / 1e6:.2f} MB", flush=True)
        for special in (False, True):
            ip = os.path.join(OUT, f"tok-{name}{'.special' if special else ''}.ids.bin")
            r = subprocess.run(["build/refdump.exe", "--mode", "tok", "-m", MODEL, "--docs", dp, "--out", ip]
                               + (["--special"] if special else []), capture_output=True, text=True)
            print(f"  special={special}: exit {r.returncode}: {r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ''}", flush=True)


if __name__ == "__main__":
    main()
