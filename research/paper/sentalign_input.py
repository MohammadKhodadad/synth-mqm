"""Segment frozen inputs and convert official SentAlign links for doc-COMET."""

import argparse
import json
import subprocess
from pathlib import Path


def linked_segments(source, target, path):
    offsets = [0, 0]
    for line in path.read_text(encoding="utf-8").splitlines():
        left, right, _ = line.split(":")
        fields = []
        for side, (sentences, indices) in enumerate(zip((source, target), map(json.loads, (left, right)), strict=True)):
            end = offsets[side] + len(indices)
            if indices != list(range(offsets[side], end)) or end > len(sentences):
                raise ValueError("SentAlign link repeats, reorders, or skips a sentence")
            fields.append(" ".join(sentences[offsets[side]:end]))
            offsets[side] = end
        if not any(fields):
            raise ValueError("empty SentAlign link")
        yield fields
    if offsets != [len(source), len(target)]:
        raise ValueError("SentAlign links do not cover both documents")


def align(args):
    import spacy

    models = {}
    groups = {}
    for line in args.inputs.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        groups.setdefault(row["pair"], []).append(row)
    with args.output.open("w", encoding="utf-8") as stream:
        for pair, rows in groups.items():
            source_lang, target_lang = pair.split("-")
            folder = args.inputs.parent / pair
            for lang in (source_lang, target_lang):
                (folder / lang).mkdir(parents=True)
                if lang not in models:
                    models[lang] = spacy.load(args.segmenters[lang])
            documents = {}
            for row in rows:
                key = row["doc_id"]
                documents[key] = segments = []
                for lang, field in ((source_lang, "src"), (target_lang, "tgt")):
                    parts = [" ".join(sentence.text.split()) for paragraph in row[field].split("\n")
                             if paragraph.strip() for sentence in models[lang](paragraph).sents if sentence.text.strip()]
                    if not parts:
                        raise ValueError("empty segmented document")
                    segments.append(parts)
                    (folder / lang / key).write_text("\n".join(parts) + "\n", encoding="utf-8")
            subprocess.run([args.sentalign, "-dir", folder, "-sl", source_lang, "-tl", target_lang,
                            "--proc-device", "cpu", "--path-backend", "cython", "--encoder", args.model,
                            "--encode-batch-size", str(args.batch_size), "--embedding-cache", args.cache],
                           check=True)
            for key, (source, target) in documents.items():
                for i, (src, tgt) in enumerate(linked_segments(source, target, folder / "output" / f"{key}.path"), 1):
                    stream.write(json.dumps({"doc_id": key, "seg_id": i, "src": src, "tgt": tgt},
                                            ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sentalign", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--segmenters", type=json.loads, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    align(parser.parse_args())
