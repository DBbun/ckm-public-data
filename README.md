# ckm-public-data

Python code, built by DBbun LLC, that loads and harmonizes **public** data for cardiovascular-kidney-metabolic (CKM) disease research.

Sources: NHANES, BRFSS, CDC PLACES, CDC/ATSDR SVI, USDA Food Access Research Atlas, Census ACS, EPA air quality (FAQSD), USRDS public tables, HRSA primary care shortage areas, Census SAHIE uninsured rates and state Medicaid expansion dates. Planned: SMART BRFSS and EPA AQS monitor data.

## What is here
- `ckm_public_data.egfr`: race-free CKD-EPI 2021 eGFR.
- `ckm_public_data.survey`: design-based NHANES estimates (Taylor linearization, domain degrees of freedom, Rao-Wu bootstrap, NCHS reliability rules).
- `ckm_public_data.loinc`: LOINC codes and unit conversions for eGFR, creatinine and urine ACR.
- `ckm_public_data.nhanes.files`: file names and availability for 2013-2014, 2015-2016, 2017-March 2020 and 2021-2023.
- `ckm_public_data.nhanes.download`: downloads XPT files to a local cache, with a SHA-256 manifest.
- `ckm_public_data.nhanes.load`: merges one cycle into one row per participant.
- `ckm_public_data.nhanes.derive`: derived CKM variables: kidney (eGFR, ACR, KDIGO G and A categories, bridged ACR for 2021-2023), diabetes, hypertension, obesity, CVD, smoking, liver (CAP, stiffness, Fatty Liver Index), food security, depressive symptoms (PHQ-9), and subgroups.

- `ckm_public_data.brfss`: BRFSS annual files 2021-2025: download, chunked loading of selected columns, and harmonization of variables whose names change across years (race, insurance), with a coverage table. High blood pressure is asked only in odd years; the social-determinants items start in 2022.
- `ckm_public_data.places`: CDC PLACES releases 2020-2025 at county, tract, ZCTA and place level via the data.cdc.gov API: paged download, optional cache, long or wide format. Kidney disease (KIDNEY) is in the 2023 release and earlier only.

- `ckm_public_data.svi`: CDC/ATSDR Social Vulnerability Index, national files for 2020 and 2022 (county, tract; ZCTA 2022 only). -999 set to missing; readable names for the overall and four theme percentile rankings.
- `ckm_public_data.food_access`: USDA ERS Food Access Research Atlas. SRAM (2025 data, 2020 tracts, SNAP-authorized stores, straight-line and driving distance) and LRAM (2019 data, 2010 tracts, large grocers).
- `ckm_public_data.acs`: ACS 5-year estimates from the Census Data API (latest 2024), for state, county, tract and ZCTA, with margins of error and whole tables for post-stratification. Needs a free key in `CENSUS_API_KEY`.
- `ckm_public_data.epa_air`: EPA downscaler (FAQSD) daily PM2.5 and ozone at tract centroids, 2002-2022 (2020 tracts from 2020; 2010-tract versions also available), streamed and reduced to annual or seasonal tract values: mean, maximum, days above the daily standard, ozone 4th-highest daily maximum.
- `ckm_public_data.usrds`: USRDS Annual Data Report reference tables (2025 ADR, 2003-2023): kidney failure incidence and prevalence by state, counts and adjusted rates per million, all causes, diabetes, other causes. USRDS publishes no public county data.
- `ckm_public_data.hrsa`: HRSA primary care Health Professional Shortage Areas (current designations, dated snapshot with a SHA-256 manifest): geographic and population-group designations, scores, and county and tract summaries. Designations describe where a shortage was declared, not measured access.
- `ckm_public_data.sahie`: Census Small Area Health Insurance Estimates (2008-2024; latest file 2024, released August 2026): percent uninsured by county and state, age and income (including adults at or below 138% of poverty), with 90% margins of error. Model-based estimates.
- `ckm_public_data.medicaid`: ACA Medicaid expansion status and implementation date for the 50 states and DC (KFF, decisions as of November 2026, kept as a dated table), with cohort years and a state-year panel for staggered-adoption designs. A newer list can be loaded from CSV.
- `ckm_public_data.geo`: links Connecticut tracts between 2020 county codes and the 2022 planning-region codes.
- `ckm_public_data.readiness`: AI-readiness scorecard for any table with a data dictionary: a status for each of ten dimensions (completeness, quality, interoperability, representation, bias, feature usability, metadata, provenance, reproducibility, fitness for purpose), by subgroup where it applies, with thresholds fixed in advance and hashed into every scorecard. Writes JSON and a one-page summary. A dimension whose inputs are not given is reported as Not assessed, never as Ready. Optional: `pip install mlcroissant` to run the Croissant validator.
- `ckm_public_data.croissant`: builds a Croissant 1.0 record with Responsible AI fields from the same data dictionary the readiness module scores. Values that are not known yet are left out, not filled in.

Install:

```
pip install "git+https://github.com/DBbun/ckm-public-data"
```

Develop and test (from a clone):

```
pip install -e ".[test]"
python -m ckm_public_data.nhanes.download --cycles 2021-2023   # set CKM_DATA_DIR to choose the cache folder
python -m pytest -q
```

Provenance: `egfr`, `survey`, the LOINC table, the download script, the loading code and the core derivations were adapted from DBbun's earlier NHANES kidney code, which is behind a pre-registered analysis (OSF, doi:10.17605/OSF.IO/EFVJW). Each module's docstring says what changed in the port.

## Rules
- This repository holds code only. **No data files are committed.** Loaders download public data into a local cache that git ignores.
- No credentialed or controlled-access data (MIMIC/PhysioNet, All of Us, N3C, dbGaP). Code for those lives in the private project repositories and runs locally only.
- Any synthetic data is labeled synthetic and is never presented as clinical evidence.

DBbun LLC, Cambridge, MA, https://dbbun.com

## License

Code: MIT License (see LICENSE). Source data are not redistributed by this package; each dataset keeps its own terms of use.
