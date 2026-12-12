"""spaCy NER maskers: model entities + the shared regex layer.

Two systems use this module:
- `spacy`: uk_core_news_trf. It only tags PER, LOC, ORG and MISC, so codes, dates, ages
  and amounts come from regex_rules (the same layer the rule-based system uses), and
  it differs from `rule` only in how it finds names, places and organisations.
- `ner13`: uk_ner_web_trf_13class (RoBERTa-large fine-tuned on NER-UK 2.0). It also tags
  jobs (JOB), dates and periods, money and quantities, so it can hide occupations,
  which neither `rule` nor `spacy` does. Document titles (DOC, e.g. a law), works of
  art (ART) and percentages (PCT) are not personal and are left alone.

Models: SPACY_MODEL env var (default uk_core_news_trf) and NER13_MODEL. The 13-class
wheel has the version "any" in its metadata, which uv and pip refuse to install, so it
is unzipped instead (see README); NER13_MODEL defaults to that folder,
.cache/models/uk_ner_web_trf_13class, and may also be an installed package name.
"""
import os
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import regex_rules  # noqa: E402

LABELS = {"PER": "PERSON", "PERS": "PERSON", "PERSON": "PERSON", "LOC": "LOC", "GPE": "LOC",
          "ORG": "ORG", "MISC": "MISC",
          # NER-UK 2.0 labels (uk_ner_web_trf_13class)
          "JOB": "DEM", "DATE": "DATETIME", "TIME": "DATETIME", "PERIOD": "DATETIME",
          "MON": "QUANTITY", "QUANT": "QUANTITY"}
SKIP = {"DOC", "ART", "PCT"}  # not about a person: never masked
NER13_MODEL = HERE.parent / ".cache" / "models" / "uk_ner_web_trf_13class"


def model_path(name):
    """A folder that holds the model somewhere below it -> the folder with config.cfg."""
    p = Path(name)
    if p.is_dir() and not (p / "config.cfg").exists():
        found = sorted(p.rglob("config.cfg"))
        if found:
            return str(found[0].parent)
    return str(name)


@lru_cache(maxsize=2)
def load(model=None):
    import spacy
    return spacy.load(model_path(model or os.environ.get("SPACY_MODEL", "uk_core_news_trf")))


def entity_spans(ents):
    """(start, end, label) triples from any NER tool -> system spans."""
    return [{"start": start, "end": end, "category": LABELS.get(label, "MISC"), "source": "ner"}
            for start, end, label in ents if label not in SKIP]


def ner_spans(doc):
    return entity_spans((e.start_char, e.end_char, e.label_) for e in doc.ents)


def combine(text, ents):
    """NER spans + the regex layer; overlaps are resolved later (longest wins)."""
    return regex_rules.find(text) + common.cluster_persons(text, ents)


def mask_spans(text, doc):
    return combine(text, ner_spans(doc))


def run(gold_docs, name="spacy", model=None):
    nlp = load(model)
    texts = [d["text"] for d in gold_docs]
    return [common.to_row(d["doc_id"], name, d["text"], mask_spans(d["text"], doc))
            for d, doc in zip(gold_docs, nlp.pipe(texts, batch_size=8))]
