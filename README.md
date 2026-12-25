# Analysis code for national dietary guidelines in 106 countries

This repository contains the analysis code for the revised manuscript “How national dietary guidelines across 106 countries address different aspects of sustainability”. It does not include data, source documents, transcription records, or generated outputs. The scripts are not runnable from this repository alone.

Use Python 3.10 or later. Install the dependencies with `python -m pip install -r requirements.txt`. Place the study-specific Data S1 workbook and companion adjudication, validation and level-3 route CSVs in `data/` with the filenames expected by the scripts. Then run from the repository root:

```sh
python scripts/01_build_final_codes.py
python scripts/02_validation.py
python scripts/03_reproduce_results.py
```

The scripts rebuild the final codes, verify the validation sample and agreement statistics, and reproduce the reported analyses from the coded inputs. They do not perform document transcription or model-based coding.
