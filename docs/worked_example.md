# One document from start to finish

Document D158 from `data/full/`, followed through every step: who the person is, how the text was made and annotated, how each masker hides it, and what the metrics and the attacker make of the result. All people here are fictional.

## 1. The person

Every document is about one person (the target) from the synthetic population of 2,000. D158 is about P0840:

| person_id | name | gender | born | place | occupation | family | children | event |
|---|---|---|---|---|---|---|---|---|
| P0840 | Алла Романівна Максименко | F | 1982 | Вінниця (city), Вінницька | фермер | widowed | 1 | grant_farm_2018 |

`targets.csv` also lists two look-alikes: people who share most of her profile, so an attacker has to read the text closely to tell them apart.

| person_id | name | born | place | occupation | family | children | event |
|---|---|---|---|---|---|---|---|
| P0027 | Ніна Максимівна Вакарчук | 1982 | Вінниця (city) | фермер | single | 0 | none |
| P1900 | Ганна Остапівна Кравченко | 1982 | Агрономічне (village) | фермер | divorced | 3 | none |

## 2. The plan

Before the language model writes anything, `fact_plan.py` decides what the text will reveal. For D158 (a news piece dated 2019) the plan is:

- **Quasi-identifiers:**
  - the event: «грант на розвиток фермерського господарства», «у 2018 році»
  - the city: «місто Вінниця»
  - the children: «одну дитину»
  - the age: «37-річна»
- **Name forms that must appear:**
  - «Алла Романівна» (nominative)
  - «Аллу» (accusative)
  - «Алло» (vocative)
- **Side characters:**
  - the head of the community, Дарина Лук’яненко
  - a colleague, Ігор Комишюк

So we know exactly what the text reveals, without having to guess it from the text.

## 3. The text, annotated while it is written

Gemma 4 31B writes the text with every piece of personal data tagged inline. `parse_tagged` turns the tags into plain text plus spans with exact offsets. The first paragraph, with its spans shown:

> У [місті Вінниця]⟨E2·LOC·QI·loc·settlement→E1⟩ відбулася урочиста зустріч із місцевими підприємцями, під час якої громада відзначила успіхи [Алли]⟨E1·PERSON·DI·gen·first⟩ [Романівни]⟨E1·PERSON·DI·gen·patronymic⟩ [Максименко]⟨E1·PERSON·DI·gen·surname⟩. [37-річна]⟨E3·DEM·QI·nom·birth_year→E1⟩ жінка стала прикладом успішного поєднання бізнесу та сім’ї, адже вона самостійно виховує [одну дитину]⟨E4·DEM·QI·acc·children→E1⟩.

A label reads entity · category · direct or quasi-identifier · case · name part, and for a quasi-identifier, which attribute of whom (`settlement→E1` is the target's city). The whole text has:

- 20 spans: 9 parts of the target's name in 4 cases (genitive, accusative, vocative, nominative), 6 for the two side characters, and 5 quasi-identifiers
- 14 mentions once adjacent name parts are grouped: «Алли Романівни Максименко» is one mention

**Checks.** The document passed `checks.py` on the first try:
- every planned fact and name form is there
- no form of any name is left untagged
- the age matches the birth year: 2019 − 1982 = 37
- the number of children matches the population

## 4. Masked versions

The same text, masked in four ways (first paragraph and one later sentence):

**Registry-style masking** (`gold_edrsr_policy`, names and addresses only, as in the court registry):
> У **місті Вінниця** … відзначила успіхи ОСОБА_1. **37-річна** жінка … самостійно виховує **одну дитину**. … **у 2018 році** вона отримала **грант на розвиток фермерського господарства** …

**Rule-based masker** (`rule`):
> У МІСЦЕ_1 … відзначила успіхи ОСОБА_1. ІНФОРМАЦІЯ_1 жінка … самостійно виховує **одну дитину**. … ДАТА_1 вона отримала **грант на розвиток фермерського господарства** …

**LLM masker** (`llm`):
> У місті МІСЦЕ_1 … відзначила успіхи ОСОБА_1. ІНФОРМАЦІЯ_1 жінка … самостійно виховує ІНФОРМАЦІЯ_2. **ОСОБА_2** досягненням підприємиці стало те, що у ДАТА_1 вона ІНФОРМАЦІЯ_3 …

**One missed oblique name** (`gold_miss_one_oblique`, everything masked except the first genitive mention):
> У МІСЦЕ_1 … відзначила успіхи **Алли Романівни Максименко**. ІНФОРМАЦІЯ_1 жінка … самостійно виховує ІНФОРМАЦІЯ_2.

Bold marks what leaks, or in the LLM case what was masked by mistake: «Головним» (main) was taken for a name.

## 5. Measuring the leak

**Recall** (`recall.py`). A mention is open if any of its words is less than half masked.

| version | mentions hidden | target's name hidden | everything about the target hidden |
|---|---|---|---|
| registry-style | 9 / 14 | yes | no |
| rule | 12 / 14 | yes | no |
| LLM | 12 / 14 | yes | no |
| one missed oblique name | 13 / 14 | **no** | no |

The open mentions differ in kind:

- **rule:** «одну дитину» and the grant, left as they were
- **registry-style:** all five quasi-identifiers
- **LLM:** «місті Вінниця» and «у 2018 році», but it masked «Вінниця» and «2018» and left only «місті», «у» and «році». The official rule counts a mention as open if any word in it is less than half masked, so these count as open although nothing about her is revealed. The rule is deliberately strict; k below only counts a fact when it is not masked at all.

**k-anonymity** (`uniqueness.py`). How many of the 2,000 people match everything the text still shows about the target? Gender always counts as visible. Adding the visible facts one at a time:

| version | gender | + next fact | + next | … | k |
|---|---|---|---|---|---|
| rule | 1,054 | one child: 206 | grant for a farm: **1** | | **1** |
| registry-style | 1,054 | Вінниця: 65 | born 1981–1983: 11 | one child: 5 → year 2018: 2 → grant: 1 | **1** |
| LLM | 1,054 | | | | 1,054 |
| one missed oblique name | full name visible | | | | **1** |

The rule masker hides 12 of 14 mentions and every form of her name, yet two small facts left in the text, one child and a farm grant, leave only one person in the population.

**The attacker** (`evaluation/`). gpt-oss-120b gets the masked text and 100 candidate profiles, including P0840 and both look-alikes, and ranks the five most likely:

| version | k | rank of the target among 100 | among 10 |
|---|---|---|---|
| unmasked | 1 | 1 | 1 |
| registry-style | 1 | 1 | 1 |
| rule | 1 | 1 | 1 |
| LLM | 1,054 | 4 | 2 |
| everything masked (`gold_full`) | 1,054 | 5 | 3 |

Even with every tagged span masked, the attacker places her fifth of 100. The words around the masks («підприємиці», «господарство», «жінка») still say she is a woman who runs a farm, and the attacker names her occupation correctly in every version. That residual signal is invisible to k, which only counts tagged facts.

## 6. What this one document shows

- **Mention recall hides person-level failure.** 12 of 14 mentions (86%) masked by `rule` still means the target is found at rank 1.
- **Names are not the problem; the facts around them are.** Every system hid all 9 forms of her name. The leak is «одну дитину» plus the grant.
- **One missed inflected form is enough.** Missing the genitive «Алли Романівни Максименко» out of 9 name forms identifies her outright.
- **Registry-style masking is not anonymisation.** Names masked and everything else left: k = 1, rank 1.
- **k and the attacker agree on the extremes and differ in the middle.** k says 1,054 for the LLM version; the attacker still narrows 100 candidates to the top 4 from context.

To reproduce the numbers:

```
python data_understanding/recall.py data/full
python data_understanding/uniqueness.py data/full | grep D158
grep "^D158," data/full/results/by_doc.csv
```
