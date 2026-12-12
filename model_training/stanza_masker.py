"""Stanza NER masker: Stanza's Ukrainian NER + the shared regex layer.

Stanza's Ukrainian model was trained on NER-UK 1.0 ("languk", 4 types: persons,
locations, organisations, misc), so like `spacy` it relies on regex_rules for codes,
dates, ages and amounts. Comparing it with `spacy` shows how much the NER model itself
matters when the rest of the pipeline is the same.

The model is downloaded on first use to ~/stanza_resources (STANZA_RESOURCES_DIR
overrides it).
"""
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import spacy_masker  # noqa: E402  (labels and the regex combination; no spaCy import)


@lru_cache(maxsize=1)
def load():
    import stanza
    return stanza.Pipeline("uk", processors="tokenize,ner", verbose=False)


def ner_spans(doc):
    return spacy_masker.entity_spans((e.start_char, e.end_char, e.type) for e in doc.ents)


def mask_spans(text, doc):
    return spacy_masker.combine(text, ner_spans(doc))


def run(gold_docs, name="stanza", nlp=None):
    nlp = nlp or load()
    return [common.to_row(d["doc_id"], name, d["text"], mask_spans(d["text"], nlp(d["text"])))
            for d in gold_docs]
