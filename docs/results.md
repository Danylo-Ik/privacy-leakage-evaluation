# Results

146 documents (50 news, 49 forum, 47 court), 37 masked versions each (the gender-neutral rewrite failed for 9 documents, which are left out of that version), N = 100 unless stated. Brackets hold 95% bootstrap intervals over documents; with 146 documents they are about ±8 points wide around 50%, so small differences are not interpreted. Tables: `data/full/results/`. Method: `attacks.md`.

## Checks

| | N = 100 | N = 10 |
|---|---|---|
| No document | 0.0% | 23.3% |
| Unmasked text | 99.3% | 100% |

Without the text the attacker finds nobody among 100 candidates, and with the full text it finds nearly everyone. What lies between comes from the text.

## Overview

Name mentions, persons and QI are recall by the open-mention rule. Persons counts people with every mention masked. Top-1 is re-identification.

| Version | Name mentions | Persons | QI | k = 1 | Top-1, N = 100 | Top-1, N = 10 | Gender |
|---|---|---|---|---|---|---|---|
| all masked (`gold_full`) | 100 | 100 | 100 | 0.0 | 13.7 [8.2–19.2] | 70.5 | 91.8 |
| DI only | 100 | 100 | 0.0 | 91.1 | 85.6 [80.1–91.1] | 98.6 | 96.6 |
| registry policy | 100 | 100 | 3.8 | 89.0 | 83.6 [77.4–89.0] | 97.9 | 97.9 |
| one oblique name left | 85.5 | 71.0 | 100 | 35.6 | 74.0 [66.4–80.8] | 92.5 | 97.9 |
| patronymic left | 75.4 | 71.2 | 100 | 0.0 | 65.8 [58.2–73.3] | 97.3 | 99.3 |
| 5% left open | 95.4 | 91.3 | 95.3 | 9.6 | 35.6 [28.1–43.2] | 76.0 | 91.8 |
| 10% left open | 91.7 | 84.7 | 90.3 | 19.2 | 46.6 [39.0–54.8] | 82.9 | 92.5 |
| 20% left open | 79.6 | 67.2 | 81.6 | 47.3 | 67.8 [60.3–75.3] | 91.1 | 93.8 |
| 40% left open | 58.0 | 40.8 | 62.9 | 84.2 | 88.4 [82.9–93.8] | 97.3 | 97.3 |
| rule-based | 98.1 | 97.0 | 50.0 | 38.4 | 61.6 [54.1–69.2] | 91.8 | 95.9 |
| spaCy NER | 95.9 | 91.8 | 56.5 | 38.4 | 59.6 [51.4–67.8] | 93.2 | 96.6 |
| LLM masker | 98.2 | 97.2 | 58.5 | 6.2 | 35.6 [28.1–42.5] | 82.9 | 90.4 |
| Stanza NER | 97.9 | 96.0 | 57.6 | 28.1 | 56.8 [49.3–65.1] | 91.1 | 96.6 |
| NER-UK 13-class | 99.4 | 98.8 | 62.1 | 6.2 | 38.4 [30.8–45.9] | 86.3 | 89.0 |
| NER-UK 13 + LLM | 99.7 | 99.4 | 80.5 | 0.0 | 25.3 [18.5–32.2] | 77.4 | 89.7 |
| only nominative masked | 57.1 | 54.1 | 100 | 50.7 | 71.9 [64.4–78.8] | 94.5 | 100 |
| diminutives left | 97.6 | 95.2 | 100 | 0.0 | 26.7 [19.2–34.2] | 76.7 | 91.8 |

All values are percentages. Versions with surrogate names and the gender-neutral rewrite are in their own section below. For k, an event's type and its year count separately, each only when its own span is visible.

![What recall promises and who stays hidden](../data/full/results/figures/headline.png)

The same data as a scatter, with every version: `figures/headline_n100.png`.

## RQ1: does recall hide person-level failure?

Yes.

- The rule-based masker hides 98.1% of name mentions and every mention of 97.0% of the people. The attacker still finds the target in 61.6% of the documents.
- The rule-based and the LLM masker cannot be told apart by name recall (98.1% and 98.2%), but the attacker succeeds in 61.6% against 35.6% of the documents, with intervals that do not overlap.
- Registry-style masking hides every name and only 3.8% of the quasi-identifiers. The attacker finds 83.6%.
- NER-UK 13-class has the highest name recall of the single systems (99.4%) and Stanza is close (97.9%), but the attacker finds 38.4% and 56.8%. The difference follows the k = 1 share (6.2% and 28.1%), not name recall. Adding the LLM masker to NER-UK raises QI recall to 80.5% and lowers top-1 to 25.3%, the lowest of all systems.

Entity-level recall is stricter than mention-level recall, but both look at names. Neither sees the quasi-identifiers, which decide the outcome once the names are gone.

## RQ2: how does risk grow with incomplete masking?

Not linearly: the first few misses cost the most. Leaving 5% of the mentions open moves top-1 from 13.7% to 35.6%. In the 71 documents where this left at least one mention open, it is 54.9%; at 10% it is 55.0% in 109 documents.

Single leaks:

- **One oblique name mention** left open: 74.0%, although 85.5% of the name mentions are masked.
- **Only nominative forms masked**: 71.9%. The names in other cases stay open, 57.1% of the mentions are masked.
- **Diminutives left open**: 26.7% against 13.7% with everything masked. Only 24 documents contain a diminutive; in those the attacker finds 66.7%.
- **The patronymic alone**: 65.8%, although no document has k = 1 and the median k is 35. k counts matches among 2,000 people, while the attacker chooses among 100. In such a list three people share the target's patronymic (median), and in 62% of the lists the target is the only one of them with the same type of event.

![Risk against incomplete masking](../data/full/results/figures/dropout.png)

## RQ5: who stays identifiable when all names are masked?

Most people. With registry-style masking 89.0% of the documents match exactly one person in the population, with only direct identifiers masked 91.1%. The attacker finds 83.6% and 85.6%.

k predicts the attack where the target's name is fully masked (all versions pooled except surrogates and the gender-neutral rewrite, which change the text in ways k does not see):

| k | Texts | Top-1, N = 100 | Top-1, N = 10 |
|---|---|---|---|
| 1 | 396 | 86.6 [81.8–90.8] | 99.5 |
| 2–5 | 285 | 63.5 [55.7–71.1] | 94.4 |
| 6–50 | 572 | 37.9 [32.7–43.5] | 86.5 |
| 51 and more | 1430 | 26.0 [21.2–31.0] | 75.8 |

The relation holds in both directions, with exceptions. At k = 1 the attacker misses about one target in seven: it overlooks details or adds some that the text does not contain. Above k = 50 it still finds 26.0%, through cues outside the annotated spans, which k cannot see.

![k and the attack](../data/full/results/figures/k_buckets.png)

### One quasi-identifier at a time

Each `gold_keep_<type>` version masks every name and every quasi-identifier except the target's facts of one type, and is scored only on the documents that mention that type. The last column is the share of the 36,537 registry decisions of 2024 that mention a masked person and have that type within 200 characters of `ОСОБА_n` (regex counts, lower bounds; `data/registry_qi.csv`).

| Left visible | Docs | k = 1 | Median k | Top-1, N = 100 | All masked, same docs | Top-1, N = 10 | In the registry |
|---|---|---|---|---|---|---|---|
| settlement | 93 | 0.0 | 22 | 75.3 [66.7–83.9] | 16.1 | 93.5 | 39.1 |
| occupation | 88 | 0.0 | 53 | 54.5 [44.3–64.8] | 15.9 | 88.6 | 26.1 |
| oblast | 40 | 0.0 | 154 | 47.5 [32.5–65.0] | 12.5 | 77.5 | 27.8 |
| birth year or age | 97 | 0.0 | 59 | 46.4 [36.1–56.7] | 11.3 | 85.6 | 3.4 |
| event (type and year) | 146 | 3.4 | 7 | 45.9 [38.4–54.1] | 13.7 | 93.8 | every decision |
| number of children | 74 | 0.0 | 220 | 39.2 [28.4–50.0] | 12.2 | 89.2 | 6.9 |
| family status | 90 | 0.0 | 416 | 26.7 [17.8–36.7] | 16.7 | 86.7 | 12.7 |

For birth year or age the two registry counts are added, so 3.4% is an upper bound of their union.

No single type identifies a person by k, yet each one lifts the attack well above full masking: a settlement alone takes it from 16.1% to 75.3%, family status, the weakest, from 16.7% to 26.7%.

The attack orders the types differently from k. k counts matches among 2,000 people, while the balanced lists are built from people with similar events. Within a list of 100 the target's event type and year are shared by a median of 4 candidates (the target included), its settlement also by 4, and the settlement is unique in the list in 20% of the documents; occupation is shared by 8.5, family status by 39.

The facts that are most dangerous alone are also the most common next to a masked person in the registry: settlement (39.1%) and occupation (26.1%) lead on both counts, and oblast (27.8%) is close behind. Birth dates, which the registry masks, are rare (3.4% with ages), and family status, the least dangerous, appears next to 12.7% of masked persons. Every decision also carries an event with its year, the case itself.

![One type at a time](../data/full/results/figures/qi_types.png)

## What leaks when everything is masked

Fully masked texts give 13.7% at N = 100 and 70.5% at N = 10, against 0.0% and 23.3% without the document. Two cues explain most of it:

- **Gender** from agreement: past-tense verbs, adjectives, "позивачка".
- **The type of event** from context: "позов", "звільнення", "учні".

Someone who knows only these two would reach 9.2% at N = 100 and 64.2% at N = 10 on the same lists. The rest comes from other unannotated context. In one forum post every fact is masked, but the boss is quoted as saying that the author is "занадто старий для цієї техніки" (too old for this machinery), which points to an age and to a tractor driver. The attacker ranks that person first among 100.

Genres differ. Fully masked news articles give 30.0%, forum posts 8.2%, court decisions 2.1%. One reason is the event: the news are about teacher awards and farm grants, which also give away the occupation. The attacker names the occupation in 84.0% of the fully masked news articles, 8.2% of the forum posts and none of the court decisions.

## Gender and other attributes

![Gender](../data/full/results/figures/gender.png)

With everything masked, the attacker names the right gender in 91.8% of the documents [87.0–95.9]; the commonest value would give 52.1%. When it answers, it is always right. The 12 misses are answers of "unknown", and all 12 are men. By genre: news 100%, forum 93.9%, court 80.9%. The 29 court decisions about women all contain "позивачка" and are all recognised; of the 18 about men, 9 are missed, since "позивач" does not settle the gender.

| | Gender | Decade of birth | Oblast | Occupation |
|---|---|---|---|---|
| commonest value | 52.1 | 25.3 | 20.5 | 17.8 |
| all masked | 91.8 | 0.7 | 0.0 | 31.5 |
| LLM masker | 90.4 | 1.4 | 9.6 | 42.5 |
| rule-based | 95.9 | 1.4 | 21.9 | 69.9 |
| registry policy | 97.9 | 30.8 | 59.6 | 71.2 |
| unmasked text | 100 | 55.5 | 61.0 | 69.9 |

Values near zero mean that the attacker answered "unknown", which counts as wrong. The unmasked text does not reach 100% because not every document mentions every attribute. Apart from gender, occupation survives masking best (31.5%), almost only in the news articles, where the event implies it.

## Surrogates and gender-neutral text

Surrogates replace the masked names with invented ones instead of placeholders such as `ОСОБА_1`; the masked spans stay the same. `naive` surrogates ignore the person's gender, `aware` ones keep it.

| Masker | Placeholders | Surrogates, naive | Surrogates, aware |
|---|---|---|---|
| rule-based | 61.6 | 48.6 [40.4–56.2] | 48.6 [40.4–56.8] |
| spaCy NER | 59.6 | 44.5 [37.0–52.7] | 47.9 [39.7–56.2] |
| LLM masker | 35.6 | 20.5 [14.4–27.4] | 23.3 [16.4–30.1] |
| Stanza NER | 56.8 | 43.2 [35.6–51.4] | 43.8 [36.3–52.1] |
| NER-UK 13-class | 38.4 | 28.8 [21.9–36.3] | 32.9 [25.3–40.4] |
| all masked | 13.7 | 12.3 [7.5–17.8] | 15.8 [10.3–21.9] |

Top-1 at N = 100. Surrogates lower top-1 by 5–15 points wherever the masker leaves something open; with everything masked the difference is within the intervals. Gender-aware surrogates give the gender away in 98.6–100% of the documents; naive ones bring it down to 78.1–89.7%.

![Surrogates](../data/full/results/figures/surrogates.png)

The gender-neutral rewrite of the fully masked texts lowers gender accuracy from 91.8% to 47.4% [39.4–55.5], below the commonest value (52.1%). The attacker answers in 64.2% of the documents and is right in 73.9% of its answers. By genre: court 29.8%, news 38.6%, forum 73.9%. Re-identification hardly changes: 15.3% [9.5–21.9] at N = 100, 55.5% at N = 10 against 70.5%.

## Comparison of the systems

Of the single systems, the LLM masker (35.6%) and NER-UK 13-class (38.4%) protect best; the rule-based (61.6%), spaCy (59.6%) and Stanza (56.8%) maskers are equal within their intervals. NER-UK 13 + LLM is the best combination (25.3%). They hide similar shares of quasi-identifiers (58.5%, 50.0% and 56.5%), so the share alone does not explain the gap; which quasi-identifiers are hidden may. In the LLM masker's output the oblast and the occupation are recovered less often (9.6% and 42.5%) than in the rule-based output (21.9% and 69.9%).

None of the systems hides gender (89.0–96.6%). Stanza leaves the occupation recoverable in 70.5% of the documents, NER-UK 13-class in 36.3%.

## A second attacker

Llama 3.3 70B (FP8, `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`) attacked the 16 main versions with the same prompts and lists. Unlike gpt-oss-120b it answers without reasoning first. Tables: `data/full/results_llama/`.

| Version | gpt-oss-120b | Llama 3.3 70B | Llama, N = 10 |
|---|---|---|---|
| no document | 0.0 | 2.1 [0.0–4.8] | 20.5 |
| all masked | 13.7 | 5.5 [2.1–9.6] | 47.9 |
| NER-UK 13 + LLM | 25.3 | 6.8 [2.7–11.0] | 47.3 |
| LLM masker | 35.6 | 11.0 [6.2–16.4] | 56.2 |
| NER-UK 13-class | 38.4 | 11.6 [6.8–17.1] | 61.6 |
| Stanza NER | 56.8 | 15.1 [9.6–20.5] | 65.1 |
| spaCy NER | 59.6 | 20.5 [14.4–26.7] | 70.5 |
| rule-based | 61.6 | 17.1 [11.6–23.3] | 67.1 |
| patronymic left | 65.8 | 9.6 [5.5–14.4] | 78.8 |
| 5% left open | 35.6 | 18.5 [12.3–25.3] | 54.1 |
| 10% left open | 46.6 | 23.3 [16.4–30.8] | 65.1 |
| 20% left open | 67.8 | 43.8 [35.6–52.1] | 80.8 |
| 40% left open | 88.4 | 72.6 [65.1–79.5] | 97.9 |
| one oblique name left | 74.0 | 51.4 [43.2–59.6] | 91.8 |
| registry policy | 83.6 | 41.1 [33.6–49.3] | 89.7 |
| DI only | 85.6 | 43.2 [34.9–51.4] | 88.4 |
| unmasked text | 99.3 | 96.6 [93.2–99.3] | 100 |

Top-1 at N = 100 unless stated.

The order of the versions holds: the Spearman rank correlation over the 17 rows is 0.87 at N = 100 and 0.92 at N = 10. Registry-style masking still leaves 41.1% of the targets findable against 5.5% with everything masked, and the LLM masker still protects better than the rule-based one (11.0% and 17.1%, with overlapping intervals).

The level does not hold. Llama finds between a seventh and a half as many targets as gpt-oss-120b wherever the names are masked and only quasi-identifiers remain (rule-based 61.6% → 17.1%, registry policy 83.6% → 41.1%, patronymic 65.8% → 9.6%), but nearly as many where a name is left open (one oblique name 74.0% → 51.4%, 40% left open 88.4% → 72.6%). Matching a name is easy; combining several quasi-identifiers to pick one of 100 profiles is what the reasoning model does better. The size of the risk that quasi-identifiers carry therefore depends on the attacker, and the gpt-oss-120b numbers are the closer of the two to an upper bound.

Gender is found as easily: 98.6% of the fully masked documents (gpt-oss-120b: 91.8%).

![Two attackers](../data/full/results_llama/figures/attackers_n100.png)

## Lists of random people

On lists filled with random people the same texts look far less protected: fully masked documents give 41.1% instead of 13.7% at N = 100, and 91.8% instead of 70.5% at N = 10. The rule-based masker moves from 61.6% to 68.5%. With such lists, part of the measured risk would come from the list and not from the text.

## Limitations

- **A strong, closed-world attacker** with complete profiles; see `attacks.md`.
- **Two attacker models and 146 short synthetic documents.** The comparison between versions carries over between the attackers (rank correlation 0.87), the absolute numbers do not.
- **Unannotated context.** Cues outside the spans are part of every result, including the fully masked texts. The manual check found 0.7 missed items per 100 spans, so a small part of the 13.7% may come from annotation gaps that are still open.
