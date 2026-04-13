import json
import unicodedata
from typing import List, Dict


class ManipuriGreedySegmenter:
    def __init__(self, suffix_map: Dict[str, str]):
        self.suffix_map = suffix_map
        self.suffixes = sorted(suffix_map.keys(), key=len, reverse=True)

    def normalize_text(self, text: str) -> str:
        return unicodedata.normalize("NFC", text.strip())

    def segment_word(self, word: str) -> Dict:
        word = self.normalize_text(word)

        if not word:
            return {
                "original": word,
                "segments": [{"text": word, "type": "STEM"}],
                "was_split": False
            }

        remaining = word
        matched_suffixes = []

        while True:
            matched = False

            for suffix in self.suffixes:
                suffix = self.normalize_text(suffix)

                if remaining.endswith(suffix) and len(remaining) > len(suffix):
                    stem_part = remaining[:-len(suffix)]

                    # avoid empty or absurd stem
                    if not stem_part:
                        continue

                    matched_suffixes.insert(0, {
                        "text": suffix,
                        "type": self.suffix_map[suffix]
                    })
                    remaining = stem_part
                    matched = True
                    break

            if not matched:
                break

        segments = []
        if remaining:
            segments.append({"text": remaining, "type": "STEM"})
        segments.extend(matched_suffixes)

        was_split = len(segments) > 1

        return {
            "original": word,
            "segments": segments,
            "was_split": was_split
        }

    def segment_sentence(self, tokens: List[str]) -> Dict:
        token_outputs = []
        for tok in tokens:
            tok = self.normalize_text(tok)
            if tok == "|":
                token_outputs.append({
                    "original": tok,
                    "segments": [{"text": "|", "type": "SEP"}],
                    "was_split": False
                })
            else:
                token_outputs.append(self.segment_word(tok))

        return {"tokens": token_outputs}

    def segment_dataset(self, sentences: List[List[str]]) -> List[Dict]:
        output = []
        for i, sent in enumerate(sentences, start=1):
            sent = [self.normalize_text(tok) for tok in sent]
            output.append({
                "sentence_id": i,
                "tokens": self.segment_sentence(sent)["tokens"]
            })
        return output


import ast
import unicodedata
from typing import List


def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = text.strip()
    text = text.replace("\u200c", "")  # ZWNJ
    text = text.replace("\u200d", "")  # ZWJ
    text = text.replace("\ufeff", "")  # BOM
    return unicodedata.normalize("NFC", text)


def load_sentences(file_path: str) -> List[List[str]]:
    sentences = []

    with open(file_path, "r", encoding="utf-8-sig") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                parsed = ast.literal_eval(line)

                if isinstance(parsed, list):
                    clean_tokens = [normalize_text(str(tok)) for tok in parsed if str(tok).strip()]
                    sentences.append(clean_tokens)
                else:
                    print(f"Skipping line {line_num}: not a list")

            except Exception as e:
                print(f"Error parsing line {line_num}: {e}")
                print(f"Line content: {line[:200]}")

    return sentences


def save_json(data, output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def debug_examples(segmenter: ManipuriGreedySegmenter, words: List[str]):
    print("\nDEBUG EXAMPLES")
    for w in words:
        result = segmenter.segment_word(w)
        print(f"{w} -> {result['segments']}")


if __name__ == "__main__":
    # Expand this carefully based on real Manipuri markers in your corpus
    suffix_map = {

    # -------------------------
    # GENITIVE / POSSESSIVE
    # -------------------------
    "গী": "GEN",
    "গীনা": "GEN_EMPH",
    "গীদা": "GEN_LOC",
    "গীগা": "GEN_CONJ",
    "গীসু": "GEN_ADD",

    # -------------------------
    # AGENT / INSTRUMENTAL
    # -------------------------
    "না": "AGENT",
    "নাসু": "AGENT_ADD",
    "নাগা": "AGENT_CONJ",

    # -------------------------
    # OBJECT / ACCUSATIVE
    # -------------------------
    "বু": "OBJ",
    "বুসু": "OBJ_ADD",
    "বুগা": "OBJ_CONJ",

    "কু": "OBJ_ALT",
    "কুসু": "OBJ_ALT_ADD",

    # -------------------------
    # LOCATIVE
    # -------------------------
    "দা": "LOC",
    "দাসু": "LOC_ADD",
    "দাগা": "LOC_CONJ",
    "দানা": "LOC_AGENT",

    # -------------------------
    # ABLATIVE / SOURCE
    # -------------------------
    "দগী": "ABL",
    "তগী": "FROM",
    "দগীনা": "ABL_EMPH",

    # -------------------------
    # ADDITIVE / EMPHATIC
    # -------------------------
    "সু": "ADD",
    "সুগা": "ADD_CONJ",

    # -------------------------
    # CONJUNCTION / LINKERS
    # -------------------------
    "গা": "CONJ",
    "গানা": "CONJ_EXT",

    # -------------------------
    # DETERMINERS / DEMONSTRATIVES
    # -------------------------
    "দি": "DET",
    "সি": "DET",
    "দিসু": "DET_ADD",
    "সিসু": "DET_ADD",

    # -------------------------
    # NOMINALIZERS
    # -------------------------
    "বা": "NMLZ",
    "পা": "NMLZ_ALT",
    "বনা": "NMLZ_EXT",
    "পনা": "NMLZ_EXT",

    # -------------------------
    # COPULA / AUX
    # -------------------------
    "নি": "COP",
    "নিসু": "COP_ADD",
    "নিগা": "COP_CONJ",

    # -------------------------
    # VERBAL / TAM (basic guesses)
    # -------------------------
    "রে": "TAM",
    "রি": "TAM",
    "লে": "TAM",
    "লু": "TAM",
    "দে": "TAM",
    "লো": "TAM",
    "খি": "TAM_PAST",
    "খ্রে": "TAM_PERF",

    # -------------------------
    # FREQUENT COMBINATIONS (important!)
    # -------------------------
    "গীসু": "GEN_ADD",
    "গীনা": "GEN_EMPH",
    "দাসু": "LOC_ADD",
    "নাসু": "AGENT_ADD",
    "বুসু": "OBJ_ADD",
    "কুসু": "OBJ_ALT_ADD",

    # -------------------------
    # EDGE / COMMON ENDINGS (for coverage)
    # -------------------------
    "না": "GENERIC",
    "বা": "GENERIC",
    "পা": "GENERIC",
    "গী": "GENERIC"
}

    input_file = "sentences.txt"
    output_file = "segmented_sentences.json"

    sentences = load_sentences(input_file)
    print(f"Loaded {len(sentences)} sentences")

    segmenter = ManipuriGreedySegmenter(suffix_map)

    # Test specific words first
    debug_words = [
        "অসিগী",
        "কম্মিটিগীসু",
        "অসিদা",
        "ৱানদগী",
        "মশামকু"
    ]
    debug_examples(segmenter, debug_words)

    segmented_data = segmenter.segment_dataset(sentences)
    save_json(segmented_data, output_file)

    print(f"\nSaved JSON to {output_file}")

    # Print first few segmented tokens
    for sent in segmented_data[:1]:
        print("\nSample sentence output:")
        for token in sent["tokens"][:15]:
            print(token)