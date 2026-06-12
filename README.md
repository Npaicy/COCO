# COCO Implementation

## Requirements

- Python 3.7
- PyTorch 1.12
- psycopg2
- Ray 2.4.0

## Datasets

We build the training databases following the instructions from the repositories [zero-shot-cost-estimation](https://github.com/DataManagementLab/zero-shot-cost-estimation) and [PRICE](https://github.com/StCarmen/PRICE). The resulting collection includes the following schemas:

```text
['basketball', 'walmart', 'financial', 'movielens',
 'carcinogenesis', 'accidents', 'tournament',
 'employee', 'geneea', 'genome', 'seznam', 'fhnk', 'consumer',
 'ssb', 'hepatitis', 'credit', 'baseball', 'tpch', 'stats', 'imdb',
 'chembl', 'ergastf1', 'grants', 'legalacts', 'sap', 'talkingdata','tpcds']
```

### Database Features

<!-- DATABASE_FEATURES_TABLE:START -->
| Dataset | Sector | Tables | Columns | Rows | Join Relations | Volume | Domain Size | Skewness | Avg. Corr. | Join Form |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BASKETBALL | Sport | 9 | 195 | 8,964,474 | 8 | 1.9GB | 8.2M | -1.0/4.2/9.8 | 0.31 | Mixed |
| WALMART | Retail | 3 | 7 | 4,617,665 | 2 | 428.2MB | 1.4K | 0.2/1.5/3.9 | 0.11 | Chain |
| FINANCIAL | Finance | 8 | 55 | 4,318,630 | 7 | 456.2MB | 4.5M | -1.4/1.7/9.7 | 0.29 | Mixed |
| MOVIELENS | Entertainment | 7 | 24 | 9,995,219 | 6 | 771.6MB | 1.3M | -1.1/0.7/2.9 | 0.09 | Mixed |
| CARCINOGENESIS | Science | 6 | 23 | 18,890,253 | 5 | 4.8GB | 19.2M | -0.9/1.2/4.1 | 0 | Star |
| ACCIDENTS | Public Safety | 3 | 43 | 1,463,093 | 2 | 179.0MB | 1.3M | 0.0/3.0/9.7 | 0.07 | Chain |
| TOURNAMENT | Sport | 9 | 106 | 10,115,278 | 8 | 1.3GB | 182.7K | -2.0/0.6/2.0 | 0.21 | Mixed |
| EMPLOYEE | Business | 6 | 24 | 11,756,946 | 5 | 1.2GB | 3.0M | -0.6/1.7/8.7 | 0.04 | Mixed |
| GENEEA | Science | 19 | 128 | 18,489,667 | 18 | 1.1GB | 624.0K | -0.5/2.5/9.8 | 0.22 | Mixed |
| GENOME | Science | 6 | 20 | 21,537,709 | 5 | 1.7GB | 997.3K | -1.0/1.7/9.3 | 0.15 | Mixed |
| SEZNAM | Technology | 4 | 14 | 5,378,514 | 3 | 334.8MB | 358.9K | -0.0/1.4/2.8 | 0 | Star |
| FHNK | General | 3 | 24 | 4,226,550 | 2 | 447.3MB | 207.8K | 0.0/2.8/9.5 | 0.07 | Chain |
| CONSUMER | Business | 3 | 24 | 13,288,721 | 2 | 1.3GB | 13.2M | -1.7/0.0/2.3 | 0.44 | Chain |
| SSB | Retail | 5 | 58 | 12,464,023 | 4 | 1.5GB | 5.7M | -6.7/-0.1/2.6 | 0.12 | Star |
| HEPATITIS | Healthcare | 7 | 26 | 25,854,056 | 6 | 2.0GB | 26.2M | -1.3/0.3/2.5 | 0.2 | Mixed |
| CREDIT | Finance | 8 | 73 | 8,234,624 | 7 | 831.5MB | 8.5M | -1.8/1.4/9.8 | 0.27 | Mixed |
| CHEMBL | Science | 9 | 80 | 3,654,682 | 16 | 1.1GB | 6.8M | -0.6/3.0/9.7 | 0.12 | Mixed |
| ERGASTF1 | Sport | 14 | 98 | 545,866 | 49 | 57.2MB | 273.7K | -1.7/1.8/9.4 | 0.29 | Mixed |
| GRANTS | Education | 12 | 51 | 2,964,332 | 21 | 813.0MB | 2.8M | -0.2/2.8/9.8 | 0.2 | Mixed |
| LEGALACTS | Legal | 5 | 33 | 1,754,397 | 6 | 290.7MB | 1.7M | -0.2/2.1/9.8 | 0.16 | Mixed |
| SAP | Business | 5 | 45 | 4,141,029 | 6 | 370.4MB | 4.6M | -1.7/1.5/6.5 | 0.18 | Mixed |
| TALKINGDATA | Technology | 8 | 25 | 68,473,918 | 10 | 6.0GB | 4.6M | -0.0/3.0/7.8 | 0.1 | Mixed |
| BASEBALL | Sport | 25 | 353 | 4,724,890 | 24 | 802.7MB | 1.1M | -2.6/2.1/9.2 | 0.33 | Mixed |
| TPCH | Retail | 8 | 61 | 8,661,245 | 7 | 1.8GB | 9.2M | -1.2/0.2/1.8 | 0.04 | Mixed |
| STATS | Education | 8 | 43 | 1,029,842 | 20 | 108.6MB | 1.8M | 0.0/3.3/9.8 | 0.38 | Mixed |
| IMDB | Entertainment | 21 | 108 | 74,168,152 | 49 | 9.1GB | 94.9M | -0.1/2.5/9.8 | 0.35 | Mixed |
| TPCDS | Retail | 20 | 375 | 190,764,397 | 30 | 23.4GB | 21.4M | -3.9/1.5/9.8 | 0.3 | Mixed |
<!-- DATABASE_FEATURES_TABLE:END -->

## Feature Preparation

Extracting features for COCO can take some time. 

```bash
python ./src/tool/pre_pipeline.py
```

## Running COCO

First, modify the configuration of PostgreSQL in GenConfig/gen_config.py and then execute the test workload to obtain the test set:

```bash
python ./src/tool/run_sql.py
```
Generating some random queries for warm-up:

```bash
python ./src/tool/generate.py --target-per-db 10 --save-path ./workload/warmup_workload.pkl
```
Generating random source workloads for validation. It will take a considerable amount of time to complete (optionally):

```bash
python ./src/tool/generate.py --target-per-db 100 --save-path ./workload/random_source_workload.pkl
```

Then start COCO training and roll-out evaluation:

```bash
python ./src/main.py
```
