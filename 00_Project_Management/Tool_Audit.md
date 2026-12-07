# Research tool audit

Current-session tests on 2026-11-14; registration is not functionality. Credentials/secret values are not recorded. No installations, permission changes, sign-in flows, paid upgrades or Zotero mutations were performed.

| Tool/route | State | Evidence / limits |
|---|---|---|
| universal-research skill | Loaded/used | Workflow/API/medical-caution references inspected |
| Exa search | Working | Original publisher/repository discovery returned results |
| Exa fetch | Execution blocked | Permission classifier timed out; not an authentication diagnosis; alternative original-source extraction used |
| Tavily search/extract | Working keyed | Search and original-page passages returned; PubMed/GEO HTML extraction sometimes failed; native APIs worked |
| Firecrawl | Working authenticated quota | Credit view 1025 remaining /1000 plan; SRTR targeted scrape HTTP200; bounded quota use, no upgrade |
| Firecrawl paper index | Working | Biomedical original/review candidates with DOI/PMID/PMCID returned; source claims still checked |
| plugin Context7 | Working | scikit-learn resolution + current leakage/calibration docs; SHAP resolution + docs |
| Separate context7 server | Registered, untested | Avoid duplicate calls; plugin route sufficient |
| GitHub MCP | Authenticated read working | Identity test and bounded repository search; no repo writes/clones/code execution |
| Zotero | Read working; empty collections | No library writes; bibliography stored locally instead |
| Hugging Face | OAuth authenticated | Read-only identity test; no model/dataset download or jobs; not needed for tabular clinical architecture |
| Playwright | Registered, untested | No necessary browser task; do not infer live browser health |
| PubMed | Working anonymous API | ESearch HTTP200; query returned24 hits and5IDs; metadata verified through Europe PMC too |
| Europe PMC | Working anonymous API | Core search + OA XML methods/results retrieval; abstracts not counted as full-text reads |
| Crossref | Working anonymous API | DOI/title/author/online/print metadata checked for selected papers |
| OpenAlex | Working anonymous lookup | One DOI-filter request HTTP200; historical429 not reproduced; no bulk citation claim |
| Semantic Scholar | Working anonymous lookup | One DOI lookup HTTP200; no broad graph guarantee |
| arXiv | Not directly tested | Foundational SHAP preprint can be cited through original arXiv URL; no claim of exhaustive arXiv search |
| Scopus/Web of Science | No subscription access verified | Not used as authenticated search databases |
| Google Scholar | Not systematically queried | Publisher outgoing links are not an executed Scholar search |
| AgentRouter hosted WebSearch | Deliberately not used | User reported HTTP422 deployment failures |
| context-mode execute/file | Working at tested checkpoints; file-analysis later intermittently blocked | Inventory, official APIs and selective extraction succeeded; later classifier timeouts are logged |
| XGBoost /LightGBM /CatBoost Context7 | Incomplete docs verification | XGBoost ID resolved; its docs query and the other resolutions were classifier-blocked; no booster API code implemented |
| context-mode batch execute | Permission-blocked | Denied client-introspection batch not tunneled through another surface |
| Native Write/Edit | Working | Authored artifacts persisted inside project |
| Source copy /mkdir command | Permission-blocked | Open-access capture could not be copied into root; no alternate copy attempted |
| Parallel agent | One completed biology workstream | Dataset delegation was blocked; dataset research performed inline; no large workflow |

Tool schemas were inspected through ToolSearch; MCP resources listing returned Hugging Face/Exa/Zotero resources. There are no dedicated PubMed/EuropePMC/Crossref/OpenAlex/Semantic Scholar tools in this session's deferred inventory; official anonymous APIs were used without account keys. Current quota values are a snapshot, not a spending approval for unlimited future work.
