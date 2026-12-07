# Reproducible retrieval commands and provenance

These are **future reproducibility instructions**, not a claim that an executable client/environment or downloaded files exist in this project. Existing universal-research client is external installation; no change to it was made. A CLI-inspection batch was blocked during this session. Native official API queries below **did run** through context-mode, with derived results captured in project registers.

## Official URLs used

- PubMed ESearch: `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=5&term=...`
- EuropePMC core search: `https://www.ebi.ac.uk/europepmc/webservices/rest/search?format=json&resultType=core&pageSize=20&query=...`
- Verified-ID query: `EXT_ID:40303229 AND SRC:MED` (substitute verified PMID).
- OA XML: `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12034883/fullTextXML` (substitute verified PMCID; not all PMC records permit this endpoint).
- Crossref registration metadata: `https://api.crossref.org/works/{URL-encoded DOI}`.
- ClinicalTrials.gov structured record: `https://clinicaltrials.gov/api/v2/studies/NCT00337220`.
- GEO SOFT: `https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE230858&targ=self&form=text&view=full`.
- BioStudies record: `https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-16238`.

Exact search strings and limits/results are in 01_Literature_Review/Search_Log.csv and Biological_Source_Register.csv. Current documented provider contracts are in the installed universal-research references; do not reuse syntax blindly across providers. Honor429/Retry-After and bounded timeouts; no account keys were used for the official APIs in this stage.

## Future installed-client invocation (requires approved execution)

```bash
python -I "C:/Users/kamle/.claude/skills/universal-research/scripts/research_client.py" --help
```

After verifying help/current API behavior and approved storage, a bounded search may be run using an **explicit new non-overwriting output path inside this project** and the provider-specific query. Do not use global installation/init templates if they conflict with this project's organization. Do not install/reconfigure functioning services or tunnel a denied operation through another tool.

## Reproduction standards

Persist raw provider metadata separately from normalized records, preserve IDs/conflicts/query pagination and retrieval dates, deduplicate by identifiers without deleting ambiguous candidates, and record extraction depth. A script output, HTML page success or OA link is not proof a PDF was downloaded/read. DOI identity matching is not claim verification. Snapshot database counts can change after2026-11-14.

Before code execution, audit the interpreter and existing environment. For downloaded/untrusted inputs use isolated import mode (`-I`), trusted script location and explicit input/output paths. Never run a downloaded repository/zip from within its directory without review.
