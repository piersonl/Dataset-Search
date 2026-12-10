"""
Build the collection: 5 topics, up to 120 Kaggle datasets each.

For every dataset it saves: title, subtitle, tags, description, file list,
column names, sample rows from up to 3 CSV/TSV files, and notebook text.
Records go to collection/. The list of datasets goes to datasets.json: keep and
publish that file, because a new Kaggle search will not return the same set.

Two passes, so the essentials land first:
  1. core: description, file list, column names, sample rows
  2. notebooks: markdown text from the top notebooks that use each dataset

One run is meant to finish the whole job: it waits out rate limits and retries
failed requests. It is safe to stop and rerun at any time.

Needs: a Kaggle API token and  pip install -r requirements.txt
Run:   python collect_data.py
"""
import json
import os
import random
import re
import tempfile
import time
import zipfile
from collections import Counter

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

OUT = "collection"
REFS = "datasets.json"

TOPICS = {
    "housing": ["housing prices", "real estate", "house sales", "home values",
                "rent", "mortgage"],
    "covid": ["covid", "coronavirus", "covid-19 vaccination", "pandemic",
              "covid-19 cases"],
    "climate": ["climate change", "weather", "temperature", "co2 emissions",
                "air quality", "precipitation"],
    "media": ["music", "spotify songs", "movies", "imdb", "netflix",
              "video games", "tv shows", "lyrics"],
    "stock market": ["stock prices", "stock market", "s&p 500", "nasdaq",
                     "dow jones", "stock market prediction"],
}
TARGET_PER_TOPIC = 120
MAX_PAGES = 5
NOTEBOOKS_PER_DATASET = 2
SAMPLE_FILES = 3          # the largest usable file plus up to two more
SAMPLE_ROWS = 3
MAX_SAMPLE_BYTES = 25 * 1024 * 1024
MAX_COLUMNS = 100
SLEEP = 1.5
RATE_LIMIT_WAITS = [30, 60, 120, 240, 300] + [900] * 8
ERROR_WAITS = [10, 30, 60]
ROUNDS = 3                # extra rounds pick up anything that failed


class RateLimited(Exception):
    """Still rate limited after every wait."""


class FetchFailed(Exception):
    """A request kept failing. The item stays unfinished and is retried."""


class Unavailable(Exception):
    """Kaggle says 403 or 404: retrying will not help."""


def status_of(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status:
        return status
    m = re.search(r"\b(401|403|404|429)\b", str(error))
    return int(m.group(1)) if m else None


def call(fn, *args, **kwargs):
    limits = errors = 0
    while True:
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            status = status_of(e)
            if status == 401:
                raise SystemExit("Kaggle rejected your API token. Check it and rerun.")
            if status in (403, 404):
                raise Unavailable(str(e)) from e
            if status == 429:
                if limits == len(RATE_LIMIT_WAITS):
                    raise RateLimited(fn.__name__) from e
                wait = RATE_LIMIT_WAITS[limits]
                limits += 1
                print(f"rate limited on {fn.__name__}, waiting {wait}s")
            else:
                if errors == len(ERROR_WAITS):
                    raise FetchFailed(f"{fn.__name__}: {e}") from e
                wait = ERROR_WAITS[errors]
                errors += 1
                print(f"{fn.__name__} failed ({e}), retrying in {wait}s")
            time.sleep(wait)


def write_json(path, data):
    """Write through a temp file so an interrupted run never leaves half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def clean_tags(tags):
    names = []
    for t in tags:
        try:
            names.append(json.loads(t)["name"])
        except Exception:
            names.append(str(t))
    return names


# ---------- step 1: which datasets ----------

def collect_refs(api):
    if os.path.exists(REFS):
        with open(REFS, encoding="utf-8") as f:
            return json.load(f)
    if os.path.exists("judgments.json"):
        print(f"WARNING: {REFS} is missing, so this is a new search. It will not "
              "match the datasets behind judgments.json.")
    refs = {}
    for topic, terms in TOPICS.items():
        count = 0
        for page in range(1, MAX_PAGES + 1):
            for term in terms:
                if count >= TARGET_PER_TOPIC:
                    break
                results = call(api.dataset_list, search=term, page=page,
                               sort_by="votes")
                time.sleep(SLEEP)
                for d in results or []:
                    if d.ref in refs or count >= TARGET_PER_TOPIC:
                        continue
                    refs[d.ref] = {
                        "topic": topic,
                        "found_by": term,
                        "title": d.title,
                        "subtitle": getattr(d, "subtitle", "") or "",
                        "tags": clean_tags([str(t) for t in getattr(d, "tags", [])]),
                    }
                    count += 1
            if count >= TARGET_PER_TOPIC:
                break
        print(f"{topic}: {count} datasets")
    write_json(REFS, refs)
    return refs


# ---------- records ----------

def record_path(ref):
    return os.path.join(OUT, ref.replace("/", "__") + ".json")


def load_record(ref, info):
    if os.path.exists(record_path(ref)):
        with open(record_path(ref), encoding="utf-8") as f:
            return json.load(f)
    return {
        "ref": ref, "topic": info["topic"], "found_by": info["found_by"],
        "title": info["title"], "subtitle": info["subtitle"], "tags": info["tags"],
        "description": "", "files": [], "columns": [],
        "sample_file": "", "sample_rows": [], "extra_samples": [],
        "notebooks": [],
        "done": {"meta": False, "files": False, "notebooks": False},
    }


# ---------- stage: description ----------

def stage_meta(api, rec):
    with tempfile.TemporaryDirectory() as tmp:
        call(api.dataset_metadata, rec["ref"], path=tmp)
        with open(os.path.join(tmp, "dataset-metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
    rec["description"] = (meta.get("info") or meta).get("description") or ""


# ---------- stage: files, columns, sample rows ----------

def file_size(f):
    v = getattr(f, "total_bytes", None)
    return int(v) if isinstance(v, (int, float)) and v > 0 else None


def api_columns(f):
    names = []
    for c in getattr(f, "columns", None) or []:
        name = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
        if name:
            names.append(str(name))
    return names


def read_head(src, name):
    sep = "\t" if name.lower().endswith(".tsv") else ","
    for enc in ("utf-8", "latin-1"):
        try:
            if hasattr(src, "seek"):
                src.seek(0)
            return pd.read_csv(src, nrows=SAMPLE_ROWS, sep=sep, encoding=enc, dtype=str,
                               on_bad_lines="skip")
        except Exception:
            continue
    return None


def head_of(folder):
    for root, _, names in os.walk(folder):
        for n in names:
            p = os.path.join(root, n)
            low = n.lower()
            if low.endswith(".zip"):
                with zipfile.ZipFile(p) as z:
                    for m in z.namelist():
                        if m.lower().endswith((".csv", ".tsv")):
                            with z.open(m) as fh:
                                return read_head(fh, m)
            elif low.endswith((".csv", ".tsv")):
                return read_head(p, n)
    return None


def sample_file(api, ref, name):
    """Columns and first rows of one file, or None if it cannot be read."""
    df = None
    for _ in range(2):  # a damaged download gets one more try
        with tempfile.TemporaryDirectory() as tmp:
            try:
                call(api.dataset_download_file, ref, name, path=tmp, quiet=True)
                df = head_of(tmp)
                break
            except Unavailable:
                return None
            except zipfile.BadZipFile:
                print(f"{ref}: damaged download of {name}")
    if df is None or not len(df.columns):
        return None
    rows = [{str(k): ("" if pd.isna(v) else str(v)[:60]) for k, v in row.items()}
            for row in df.head(SAMPLE_ROWS).to_dict("records")]
    return {"file": name, "columns": [str(c) for c in df.columns], "rows": rows}


def stage_files(api, rec):
    res = call(api.dataset_list_files, rec["ref"])
    files = [{"name": f.name, "size": file_size(f), "columns": api_columns(f)}
             for f in (res.files if res else [])]
    usable = [f for f in files
              if f["name"].lower().endswith((".csv", ".tsv"))
              and f["size"] is not None and f["size"] <= MAX_SAMPLE_BYTES]
    usable.sort(key=lambda f: -f["size"])

    samples = []
    for f in usable[:SAMPLE_FILES]:
        time.sleep(SLEEP)
        samples.append(sample_file(api, rec["ref"], f["name"]))

    main = samples[0] if samples else None
    extras = [s for s in samples[1:] if s]
    columns = list(main["columns"]) if main else []
    for f in files:
        columns += f["columns"]
    for s in extras:
        columns += s["columns"]

    rec["files"] = files
    rec["sample_file"] = main["file"] if main else ""
    rec["sample_rows"] = main["rows"] if main else []
    rec["extra_samples"] = extras
    rec["columns"] = list(dict.fromkeys(columns))[:MAX_COLUMNS]


# ---------- stage: notebooks ----------

def notebook_markdown(path):
    try:
        with open(path, encoding="utf-8") as f:
            nb = json.load(f)
        return "\n".join("".join(c.get("source", "")) for c in nb.get("cells", [])
                         if c.get("cell_type") == "markdown")
    except (ValueError, AttributeError, TypeError):
        print(f"skipping unreadable notebook {os.path.basename(path)}")
        return ""


def stage_notebooks(api, rec):
    texts = []
    kernels = call(api.kernels_list, dataset=rec["ref"], sort_by="voteCount",
                   page_size=NOTEBOOKS_PER_DATASET)
    for k in kernels or []:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                call(api.kernels_pull, k.ref, path=tmp)
            except Unavailable:
                continue
            for name in os.listdir(tmp):
                if name.endswith(".ipynb"):
                    texts.append({"notebook": k.ref,
                                  "text": notebook_markdown(os.path.join(tmp, name))})
        time.sleep(SLEEP)
    rec["notebooks"] = texts


# ---------- driver ----------

PASSES = {
    "core": [("meta", stage_meta), ("files", stage_files)],
    "notebooks": [("notebooks", stage_notebooks)],
}


def run_pass(api, refs, pass_name, stages):
    """Run every unfinished stage once. Returns how many datasets still need work."""
    unfinished = worked = 0
    for ref, info in refs.items():
        rec = load_record(ref, info)
        todo = [(key, fn) for key, fn in stages if not rec["done"][key]]
        if not todo:
            continue
        for key, fn in todo:
            try:
                fn(api, rec)
                rec["done"][key] = True
            except Unavailable as e:
                print(f"{ref}: {key} not available on Kaggle ({e})")
                rec["done"][key] = True
            except FetchFailed as e:
                print(f"{ref}: {key} will be retried ({e})")
            except RateLimited:
                write_json(record_path(ref), rec)
                raise
            time.sleep(SLEEP)
        write_json(record_path(ref), rec)
        unfinished += not all(rec["done"][key] for key, _ in stages)
        worked += 1
        time.sleep(random.uniform(2.5, 4.5))
        if worked % 10 == 0:
            print(f"{pass_name}: {worked} datasets processed (latest: {ref})")
    return unfinished


def print_status(refs):
    count = Counter()
    per_topic = Counter()
    for ref, info in refs.items():
        if not os.path.exists(record_path(ref)):
            continue
        r = load_record(ref, info)
        count["saved"] += 1
        per_topic[r["topic"]] += 1
        count["description"] += bool(r["description"])
        count["columns"] += bool(r["columns"])
        count["sample rows"] += bool(r["sample_rows"] or r["extra_samples"])
        count["notebook text"] += any(x["text"].strip() for x in r["notebooks"])
    print(f"\n{count['saved']}/{len(refs)} saved | " + " | ".join(
        f"{k} {count[k]}" for k in
        ("description", "columns", "sample rows", "notebook text")))
    print("per topic:", dict(per_topic))


def main():
    os.makedirs(OUT, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    left = 0
    try:
        refs = collect_refs(api)
        print("Working set:", dict(Counter(i["topic"] for i in refs.values())))
        for pass_name, stages in PASSES.items():
            print(f"\n--- pass: {pass_name} ---")
            for _ in range(ROUNDS):
                unfinished = run_pass(api, refs, pass_name, stages)
                if not unfinished:
                    break
            left += unfinished
            print_status(refs)
    except (RateLimited, FetchFailed, Unavailable) as e:
        raise SystemExit(f"\nStopped: {e}. Progress is saved; run again later.")
    if left:
        raise SystemExit("\nSome requests still failed. Run again to finish them.")
    print("\nAll passes complete.")


if __name__ == "__main__":
    main()