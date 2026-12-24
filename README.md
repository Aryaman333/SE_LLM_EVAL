# Do Language Models Preserve Response Diversity in Software Engineering Surveys?

[Revised paper](paper/paper_jss.pdf) · [Summary](results/survey_summary.csv) · [Item counts](results/survey_items.csv)

The primary comparison uses five model panels. Three more recent models also appear under two zero-shot prompts. The 11 panels contain 1,320 answers. The human file has 314 aggregate rows and 551 nonblank answer counts. The unique participant count is unverified. The experience column duplicates question text.

## Offline reproduction

Use Python 3.10 or newer from this directory. The following commands require no packages, network access or credentials.

```sh
python3 -m unittest inference.test_reanalysis
python3 -m inference.run_statistics
python3 -m inference.astra
```

The first command checks the metrics, subsample calculations, panels and dry-run plan. The second regenerates the two CSVs and five LaTeX tables. The last prints the prospective Astra request count without calling an API. Build the PDF with Tectonic using `cd paper && tectonic paper_jss.tex`. A first build may fetch TeX packages.

## Reading the files

* Historical models use the ten-profile files in LLM_Responses. P4 denotes the later child-persona prompt with a worked example, P4Z removes the example and P5 requests an explanation without an example.
* The counts column uses option numbers joined by + within sets. Each set is followed by its frequency. Multiple selections on single-choice questions count as invalid for TV and JS. Entropy and agreement use observed sets. The optional valid_tv column excludes invalid answers and stays blank when none remain.
* Human matched entropy and sampling_tv are exact finite-sample expectations. Human self-distance is zero by construction. The leave-one-out range varies the included questions. It is not a confidence interval.
* The archived experience test, label-encoded t-tests, column-based kappa and comparisons against GPT-3.5 are retired. Historical reports, notebooks, old scripts, Qasper experiments and other manuscripts in the full repository are outside this workflow. Earlier results files have been retained for provenance.

## Prospective Astra extension

No Astra outputs are included. Only a deliberate `python3 -m inference.astra --execute` with OPENAI_API_KEY set in the environment sends billable requests. It uses the OpenAI Responses endpoint, provider defaults and the original P4 prompt schedule. The live path is untested. It writes a resumable CSV under LLM_Responses. Keep response IDs private. Do not commit the checkpoint. A complete panel adds a separate summary and item rows on rerun. The fixed five-model manuscript tables intentionally exclude prospective results. A partial checkpoint blocks analysis until completed or moved aside.

Before submission, verify recruitment, ethics and reuse permissions, the original questionnaire and the historical prompt records. Complete author declarations. This is an archival research draft.

## Sensitivity checks

Table 5 reports both valid-only distance and retained item count. The option gap gives partial credit for overlaps by comparing selection frequencies one option at a time. The nine later panels include metadata. Tests check each panel against its configuration and compare identifiers with final answers. The GitHub workflow reruns the offline tests and checks for changes in generated tables.
