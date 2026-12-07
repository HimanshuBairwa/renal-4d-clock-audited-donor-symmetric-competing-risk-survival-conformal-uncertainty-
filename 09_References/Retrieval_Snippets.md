# Retrieval snippets used in this research stage

These are preserved **research provenance snippets**, not an implemented ML pipeline. They were run through context-mode for read-only discovery/extraction. Results were then saved with native Write/Edit into project registers. Future executions must retain rate limits/timeouts and use approved output paths; these snippets print results and do not acquire restricted data or train a model.

## Recent Europe PMC discovery (JavaScript)

```javascript
const queries = [
  ['ev-transplant', '(TITLE_ABS:"kidney transplant" OR TITLE_ABS:"renal transplant") AND (TITLE_ABS:"extracellular vesicle" OR TITLE_ABS:exosomal) AND FIRST_PDATE:[2024-01-01 TO 2026-11-14]'],
  ['complement-transplant', '(TITLE_ABS:"kidney transplant" OR TITLE_ABS:"renal transplant") AND TITLE_ABS:complement AND FIRST_PDATE:[2024-01-01 TO 2026-11-14]'],
  ['ml-transplant', 'TITLE_ABS:"kidney transplant" AND (TITLE_ABS:"machine learning" OR TITLE_ABS:calibration OR TITLE_ABS:multimodal) AND FIRST_PDATE:[2024-01-01 TO 2026-11-14]']
];
for (const [label, query] of queries) {
  try {
    const url = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=20&query=' + encodeURIComponent(query);
    const response = await fetch(url, {signal: AbortSignal.timeout(25000)});
    if (!response.ok) {
      console.log(label, 'HTTP', response.status, 'Retry-After', response.headers.get('retry-after'));
      continue; // Record a failure; do not retry early.
    }
    const data = await response.json();
    console.log(label, 'query=', query, 'hits=', data.hitCount, 'returned=', data.resultList.result.length);
    for (const paper of data.resultList.result) {
      console.log([paper.id, paper.pmcid || '', paper.firstPublicationDate, paper.doi || '', paper.title].join(' | '));
    }
  } catch (error) {
    console.log(label, error.message);
  }
}
```

This retrieves only the first page. It is not an exhaustive systematic-review downloader.

## Crossref identity extraction (JavaScript)

```javascript
const checks = [
  ['10.1038/s41390-026-04866-z', 'Detecting hidden threats'],
  ['10.3390/ijms25105139', 'Efficacy of Integrated Risk Score'],
  ['10.1111/cts.70572', 'Identification of Urinary Exosomal'],
  ['10.1097/TP.0000000000005880', 'Urinary Extracellular Vesicles'],
  ['10.1136/bmj.l4923', 'Prediction system for risk']
];
for (const [doi, titlePrefix] of checks) {
  try {
    const response = await fetch('https://api.crossref.org/works/' + encodeURIComponent(doi), {signal: AbortSignal.timeout(20000)});
    if (!response.ok) {
      console.log(doi, 'HTTP', response.status, 'Retry-After', response.headers.get('retry-after'));
      continue;
    }
    const record = (await response.json()).message;
    console.log(JSON.stringify({
      doi: record.DOI, title: record.title?.[0], journal: record['container-title']?.[0],
      authors: record.author?.map(a => [a.given, a.family].filter(Boolean).join(' ')),
      online: record['published-online']?.['date-parts'], print: record['published-print']?.['date-parts'],
      type: record.type, updates: record['update-to'] || [],
      title_prefix_match: record.title?.[0]?.toLowerCase().startsWith(titlePrefix.toLowerCase())
    }));
  } catch (error) {
    console.log(doi, error.message);
  }
}
```

Prefix agreement was supplemented by manual full-title/publisher matching. It is not an automated assertion that the entire paper or its numerical results were verified. Deposited markup and name/date conflicts remain source-specific records.

## Selected OA methods/results (Python)

Run with isolated import mode (`python -I`) from a trusted script location. `defusedxml` was available to the research runtime; audit a future environment before relying on it.

```python
import urllib.request
from defusedxml import ElementTree as ET

pmcid = "PMC12034883"
url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
with urllib.request.urlopen(url, timeout=25) as response:
    root = ET.fromstring(response.read(3_000_000))
paragraphs = [
    " ".join("".join(p.itertext()).split())
    for p in root.findall(".//body//p") + root.findall(".//back//p")
]
for term in ["An additional 36", "C3", "45%", "cross-validation"]:
    matches = [p for p in paragraphs if term.lower() in p.lower()]
    if not matches:
        print(term, "not located in paragraph scan")
        continue
    paragraph = matches[0]
    start = max(0, paragraph.lower().find(term.lower()) - 80)
    print(term + ": " + paragraph[start:start + 540])
```

Selected passages were read for evidence; this is not comprehensive full-text reading or a local PDF download. A bounded paragraph scan can miss tables/footnotes/terms. No-match is not proof of absence.

## ClinicalTrials.gov metadata (JavaScript)

```javascript
for (const id of ['NCT00337220', 'NCT00270712', 'NCT01714440', 'NCT03615235']) {
  const response = await fetch('https://clinicaltrials.gov/api/v2/studies/' + id, {signal: AbortSignal.timeout(20000)});
  if (!response.ok) {
    console.log(id, 'HTTP', response.status);
    continue;
  }
  const record = (await response.json()).protocolSection;
  console.log(JSON.stringify({
    id: record.identificationModule.nctId,
    title: record.identificationModule.briefTitle,
    status: record.statusModule.overallStatus,
    start: record.statusModule.startDateStruct,
    completion: record.statusModule.completionDateStruct,
    enrollment: record.designModule.enrollmentInfo,
    countries: [...new Set(record.contactsLocationsModule?.locations?.map(x => x.country) || [])],
    sharing: record.ipdSharingStatementModule || null
  }));
}
```

Estimated enrollment is not actual acquired patient count. An IPD narrative about returning results to participants is not permission for researcher data download. Registry metadata may change after this checkpoint.

## Strict CSV width checks (Python)

```python
from pathlib import Path
import csv

root = Path("C:/Users/kamle/OneDrive/Desktop/BTP PROJECT")
for path in sorted(root.rglob("*.csv")):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream, strict=True))
    width = len(rows[0]) if rows else 0
    bad = [(i + 1, len(row)) for i, row in enumerate(rows) if len(row) != width]
    print(path.relative_to(root), len(rows) - 1, width, bad)
```

This checks structure, not scientific truth or citation validity. The first audit found one short evidence row; it was corrected. Final verification is recorded separately.
