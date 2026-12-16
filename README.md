# ckm-public-data

Shared Python code used by DBbun LLC's three NIMHD SCHARE entries (Data Integration, Smart Devices, Digital Twins). It loads and harmonizes **public** data for cardiovascular-kidney-metabolic (CKM) disease research.

Planned sources: NHANES, BRFSS / SMART BRFSS, CDC PLACES, CDC/ATSDR SVI, USDA Food Access Research Atlas, Census ACS, EPA air quality (AQS, FAQSD), USRDS public tables, and the dates each state expanded Medicaid.

## Rules
- This repository holds code only. **No data files are committed.** Loaders download public data into a local cache that git ignores.
- No credentialed or controlled-access data (MIMIC/PhysioNet, All of Us, N3C, dbGaP). Code for those lives in the private challenge repositories and runs locally only.
- Any synthetic data is labeled synthetic and is never presented as clinical evidence.

## Status
Private for now. It is planned to become public, for reuse by other researchers, around the Phase I submission (Jan 22, 2027) or at the start of Phase II.

DBbun LLC, Cambridge, MA, https://dbbun.com
