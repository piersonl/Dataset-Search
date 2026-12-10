# Kaggle dataset search evaluation

30 queries with narratives (`queries.json`) and pooled relevance judgments on a
0 to 3 scale (`judgments.json`), comparing four dataset representations under
BM25 and a dense retriever.

0 to 3 scale:
0 - not relevant at all
1 - loosely related
2 - closely related but doesn’t have everything the user may want (could potentially be matched with another dataset to reach 3 quality)
3 - has everything the user was looking for


## Run

Set up a Kaggle API token, then:

    pip install -r requirements.txt
    python collect_data.py             # builds collection/ (takes hours)
    python search_and_judge.py         # judge anything still unjudged
    python search_and_judge.py summary # nDCG@10 tables, per-query CSV, qrels

`datasets.json` fixes which datasets are collected. Their contents on Kaggle can
change or be removed, so a later run may not give identical scores.
