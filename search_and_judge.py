"""
Dataset search evaluation for the final project.

Representations (each built per dataset):
  R1  title + subtitle + description
  R2  R1 + column names
  R3  R2 + sample rows
  R4  R3 + notebook text (datasets with no notebook text just keep R3 text)

Retrievers: BM25 and a dense model (MaxP over chunks, so appended fields are
not cut off by the model's input limit). 4 representations x 2 retrievers = 8 systems.

Every system is scored on the full collection and on four subsets, so that a field
is also tested where it exists (for the rest, a representation falls back to the
text it has, which dilutes the average):
  notebooks      datasets with notebook text
  columns        datasets with column names
  sample rows    datasets with sample rows
  all fields     datasets with all three

Judging is pooled: the top 10 of every system on the full collection and on each
subset are merged, shuffled, and shown one at a time with a standard card, so you
can't tell which system found what. Existing judgments are kept; only datasets not
yet judged for a query are shown.

  python search_and_judge.py            judge whatever is still unjudged
  python search_and_judge.py pools      show how many results are left to judge
  python search_and_judge.py summary    nDCG@10 tables, per-query CSV, qrels file

A table only uses queries whose top-10 results are all judged, and says how many.

Add --bm25-only to run without the dense model (not recommended before judging:
adding it later grows the pool and you would have to judge more).

Needs: pip install -r requirements.txt
Run collect_data.py first. Run from the folder that contains collection/,
datasets.json and queries.json.
"""
import csv
import glob
import hashlib
import json
import math
import os
import random
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

COLLECTION = "collection"
QUERIES = "queries.json"
REFS = "datasets.json"
JUDGMENTS = "judgments.json"
TOP_K = 10
CHUNK_WORDS = 150
MAX_DESC_WORDS = 1500
MAX_NB_WORDS = 1500
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

REPS = ["R1 title+desc", "R2 +columns", "R3 +sample rows", "R4 +notebooks"]
LEVELS = ["vague", "pointed", "specific"]
FIELDS = ["notebooks", "columns", "sample rows"]
SUBSETS = FIELDS + ["all fields"]
TABLES = ["full"] + SUBSETS

SCALE = """Relevance scale (judge from the narrative's point of view):
  0 = not relevant
  1 = related topic, but would not really help
  2 = useful, but missing something the searcher needs
  3 = exactly what the searcher needs"""

STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
        "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
        "with", "i", "my", "me", "we", "our", "need", "looking"}


# ---------- text ----------

def tokenize(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)  # split CamelCase
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def cap_words(text, n):
    words = text.split()
    return " ".join(words[:n])


def sample_text(rec):
    samples = []
    if rec.get("sample_rows"):
        samples.append((rec.get("sample_file", ""), rec["sample_rows"]))
    for e in rec.get("extra_samples") or []:
        samples.append((e["file"], e["rows"]))
    lines = []
    for fname, rows in samples:
        for row in rows:
            body = "; ".join(f"{k}: {v}" for k, v in row.items() if v)
            lines.append(f"{fname} row: {body[:400]}")
    return "\n".join(lines)


def build_reps(rec):
    desc = cap_words(clean_text(rec.get("description")), MAX_DESC_WORDS)
    r1 = f"{rec['title']}. {rec.get('subtitle') or ''}. {desc}"
    cols = ", ".join(rec.get("columns") or [])
    r2 = r1 + (f"\nColumns: {cols}" if cols else "")
    rows = sample_text(rec)
    r3 = r2 + (f"\nSample rows:\n{rows}" if rows else "")
    nb = cap_words(clean_text(" ".join(n["text"] for n in rec.get("notebooks") or [])),
                   MAX_NB_WORDS)
    r4 = r3 + (f"\nNotebooks: {nb}" if nb else "")
    flags = {"notebooks": bool(nb.strip()), "columns": bool(cols),
             "sample rows": bool(rows.strip())}
    return [r1, r2, r3, r4], flags


def load_records():
    records = []
    for path in sorted(glob.glob(os.path.join(COLLECTION, "*.json"))):
        with open(path, encoding="utf-8") as f:
            records.append(json.load(f))
    if not records:
        sys.exit(f"No records in {COLLECTION}/. Run collect_data.py first.")
    expected = set()
    if os.path.exists(REFS):
        with open(REFS, encoding="utf-8") as f:
            expected = set(json.load(f))
    done = {r["ref"] for r in records if all(r["done"].values())}
    unfinished = (expected | {r["ref"] for r in records}) - done
    if unfinished and "--allow-incomplete" not in sys.argv:
        sys.exit(f"{len(unfinished)} datasets are missing or unfinished. Run "
                 "collect_data.py again, or add --allow-incomplete.")
    return records


def load_collection():
    records = load_records()
    texts = [[] for _ in REPS]
    flags = []
    for rec in records:
        reps, fl = build_reps(rec)
        for i, t in enumerate(reps):
            texts[i].append(t)
        flags.append(fl)
    masks = {name: np.array([f[name] for f in flags]) for name in FIELDS}
    masks["all fields"] = np.logical_and.reduce([masks[n] for n in FIELDS])
    return records, texts, masks


# ---------- retrievers ----------

def chunk_words(text, size=CHUNK_WORDS):
    words = text.split()
    if not words:
        return [""]
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def embed_rep(model, texts, key):
    path = f"dense_cache_{key}.npz"
    digest = hashlib.md5(("\n".join(texts) + MODEL_NAME).encode("utf-8")).hexdigest()
    if os.path.exists(path):
        d = np.load(path)
        if str(d["digest"]) == digest:
            return d["emb"], d["starts"]
    chunks, starts = [], []
    for t in texts:
        starts.append(len(chunks))
        chunks += chunk_words(t)
    print(f"Embedding {len(chunks)} chunks for {key} (cached afterwards)...")
    emb = model.encode(chunks, batch_size=64, normalize_embeddings=True,
                       show_progress_bar=True)
    emb = np.asarray(emb, dtype=np.float32)
    starts = np.array(starts)
    np.savez(path, emb=emb, starts=starts, digest=digest)
    return emb, starts


def compute_scores(queries, texts, use_dense):
    """scores[system][qid] -> array of one score per dataset."""
    scores = {}
    q_tokens = {q["id"]: tokenize(q["query"]) for q in queries}
    for i, rep in enumerate(REPS):
        bm = BM25Okapi([tokenize(t) for t in texts[i]])
        scores[f"BM25 | {rep}"] = {
            qid: np.asarray(bm.get_scores(toks), dtype=float)
            for qid, toks in q_tokens.items()}
    if use_dense:
        model = SentenceTransformer(MODEL_NAME)
        qvecs = np.asarray(model.encode([q["query"] for q in queries],
                                        normalize_embeddings=True))
        for i, rep in enumerate(REPS):
            emb, starts = embed_rep(model, texts[i], f"R{i + 1}")
            per_q = {}
            for q, qv in zip(queries, qvecs):
                sims = emb @ qv
                per_q[q["id"]] = np.maximum.reduceat(sims, starts)
            scores[f"Dense | {rep}"] = per_q
    return scores


def ranking(sc, allowed=None, positive_only=False):
    out = []
    for i in np.argsort(-sc, kind="stable"):
        if positive_only and sc[i] <= 0:
            break
        if allowed is not None and not allowed[i]:
            continue
        out.append(int(i))
        if len(out) == TOP_K:
            break
    return out


def build_rankings(scores, refs, masks):
    """rankings[table][system][qid] -> top-10 refs, for the full collection and subsets."""
    rankings = {t: {} for t in TABLES}
    for system, per_q in scores.items():
        bm = system.startswith("BM25")
        for table in TABLES:
            mask = None if table == "full" else masks[table]
            rankings[table][system] = {
                qid: [refs[i] for i in ranking(sc, mask, bm)] for qid, sc in per_q.items()}
    return rankings


def needed_refs(rankings, table, qid):
    return {r for system in rankings[table] for r in rankings[table][system][qid]}


def build_pools(queries, rankings):
    pools = {}
    for q in queries:
        qid = q["id"]
        refs = set()
        for table in TABLES:
            refs |= needed_refs(rankings, table, qid)
        pool = sorted(refs)
        random.Random(qid).shuffle(pool)  # same order every session
        pools[qid] = pool
    return pools


# ---------- judgments ----------

def load_judgments():
    if os.path.exists(JUDGMENTS):
        with open(JUDGMENTS, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_judgments(data):
    with open(JUDGMENTS, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def sync_entries(data, queries):
    for q in queries:
        key = str(q["id"])
        entry = data.get(key)
        if entry is None or entry["query"] != q["query"]:
            data[key] = {"query": q["query"], "level": q["level"],
                         "topic": q.get("topic", ""), "judgments": {}}
        else:
            entry["level"] = q["level"]
            entry["topic"] = q.get("topic", "")


def show_card(rec):
    print("\n" + "-" * 70)
    print(f"{rec['title']}  ({rec['ref']})")
    if rec.get("subtitle"):
        print(f"subtitle: {rec['subtitle']}")
    names = [f["name"] if isinstance(f, dict) else str(f) for f in rec.get("files", [])]
    print(f"files: {', '.join(names[:5])}")
    print(f"columns: {', '.join((rec.get('columns') or [])[:20])}")
    if rec.get("sample_rows"):
        row = "; ".join(f"{k}: {v}" for k, v in rec["sample_rows"][0].items() if v)
        print(f"sample row: {row[:200]}")
    print(f"description: {clean_text(rec.get('description'))[:350]}")


# ---------- metrics ----------

def ndcg(ranked, judged):
    dcg = sum((2 ** judged.get(r, 0) - 1) / math.log2(i + 2) for i, r in enumerate(ranked))
    ideal = sorted((2 ** s - 1 for s in judged.values()), reverse=True)[:TOP_K]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else None


def table_rows(queries, data, rankings, table, subset_refs):
    """Queries whose top-10 results for this table are all judged."""
    rows = []
    for q in queries:
        qid = q["id"]
        judged = data[str(qid)]["judgments"]
        if any(r not in judged for r in needed_refs(rankings, table, qid)):
            continue
        if table != "full":
            judged = {r: s for r, s in judged.items() if r in subset_refs[table]}
        rows.append({"q": q, "scores": {system: ndcg(rankings[table][system][qid], judged)
                                        for system in rankings[table]}})
    return rows


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def table_title(table, size, n_queries, n_total):
    where = ("full collection" if table == "full"
             else f"{table} subset only")
    return (f"Mean nDCG@{TOP_K}, {where} ({size} datasets, "
            f"{n_queries} of {n_total} queries judged)")


def print_table(title, rows, systems):
    print(f"\n{title}")
    print(f"{'system':<26}{'all':>8}" + "".join(f"{l:>10}" for l in LEVELS))
    for system in systems:
        cells = [mean(r["scores"][system] for r in rows)]
        for l in LEVELS:
            cells.append(mean(r["scores"][system] for r in rows if r["q"]["level"] == l))
        print(f"{system:<26}" + f"{cells[0]:>8.3f}" + "".join(f"{c:>10.3f}" for c in cells[1:]))


def print_changes(title, rows, systems):
    """Mean change in nDCG when one field is added, and how many queries moved."""
    print(f"\n{title}")
    for ret in ("BM25", "Dense"):
        for a, b in zip(REPS, REPS[1:]):
            x, y = f"{ret} | {a}", f"{ret} | {b}"
            if x not in systems:
                continue
            d = [r["scores"][y] - r["scores"][x] for r in rows
                 if r["scores"][x] is not None and r["scores"][y] is not None]
            if d:
                print(f"  {ret:<6}{a + ' -> ' + b:<38} mean {mean(d):+.3f}   "
                      f"up {sum(v > 0.01 for v in d):>2}  down {sum(v < -0.01 for v in d):>2}  "
                      f"of {len(d)}")


def print_summary(queries, data, rankings, subset_refs, sizes):
    systems = list(rankings["full"])
    results = {t: table_rows(queries, data, rankings, t, subset_refs) for t in TABLES}
    incomplete = [t for t in TABLES if len(results[t]) < len(queries)]
    for t in TABLES:
        if results[t]:
            print_table(table_title(t, sizes[t], len(results[t]), len(queries)),
                        results[t], systems)
    if incomplete:
        print("\nNOTE: " + ", ".join(incomplete) + " not fully judged yet, so those "
              "tables use fewer queries. Run the script without arguments to judge the rest.")

    print("\n\nMean change in nDCG when a field is added (queries up/down by more than 0.01)")
    for t in TABLES:
        if results[t]:
            print_changes(f"[{t}]", results[t], systems)

    rows = results["full"]
    print("\n\nQueries where adding a field changed nDCG the most (full collection)")
    for ret in ("BM25", "Dense"):
        if f"{ret} | {REPS[0]}" not in systems:
            continue
        for a, b in zip(REPS, REPS[1:]):
            deltas = []
            for r in rows:
                x, y = r["scores"][f"{ret} | {a}"], r["scores"][f"{ret} | {b}"]
                if x is not None and y is not None:
                    deltas.append((y - x, r["q"]))
            deltas = [d for d in deltas if abs(d[0]) >= 0.05]
            deltas.sort(key=lambda d: d[0])
            print(f"\n  {ret}: {a} -> {b}")
            for d, q in deltas[::-1][:2]:
                if d > 0:
                    print(f"    helped {d:+.2f}  [{q['level']}] {q['query']}")
            for d, q in deltas[:2]:
                if d < 0:
                    print(f"    hurt   {d:+.2f}  [{q['level']}] {q['query']}")

    by_table = {t: {r["q"]["id"]: r["scores"] for r in results[t]} for t in TABLES}
    fmt = lambda v: "" if v is None else f"{v:.4f}"
    with open("results_per_query.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "topic", "level", "query"]
                   + [f"{t}: {s}" for t in TABLES for s in systems])
        for q in queries:
            row = [q["id"], q.get("topic", ""), q["level"], q["query"]]
            for t in TABLES:
                sc = by_table[t].get(q["id"])
                row += [fmt(sc[s]) if sc else "" for s in systems]
            w.writerow(row)
    with open("qrels.txt", "w", encoding="utf-8") as f:
        for q in queries:
            for ref, score in sorted(data[str(q["id"])]["judgments"].items()):
                f.write(f"{q['id']} 0 {ref} {score}\n")
    print("\nWrote results_per_query.csv and qrels.txt")


# ---------- main ----------

def main():
    args = sys.argv[1:]
    use_dense = "--bm25-only" not in args
    if use_dense and SentenceTransformer is None:
        print("The dense retriever needs sentence-transformers:\n"
              "  python -m pip install sentence-transformers\n"
              "Or run with --bm25-only (but judging before the dense model is in "
              "means judging more later).")
        return
    cmd = next((a for a in args if not a.startswith("--")), None)

    records, texts, masks = load_collection()
    refs = [r["ref"] for r in records]
    by_ref = {r["ref"]: r for r in records}
    subset_refs = {n: {refs[i] for i in np.flatnonzero(masks[n])} for n in SUBSETS}
    sizes = {"full": len(refs), **{n: len(v) for n, v in subset_refs.items()}}
    with open(QUERIES, encoding="utf-8") as f:
        queries = json.load(f)
    print(f"{len(records)} datasets, {len(queries)} queries. Subsets: "
          + ", ".join(f"{n} {sizes[n]}" for n in SUBSETS))

    scores = compute_scores(queries, texts, use_dense)
    rankings = build_rankings(scores, refs, masks)
    pools = build_pools(queries, rankings)
    data = load_judgments()
    sync_entries(data, queries)

    absent = {r for e in data.values() for r in e["judgments"]} - set(refs)
    if absent:
        print(f"WARNING: {len(absent)} judged datasets are not in the collection; "
              "they still count toward ideal DCG and will lower nDCG.")

    todo = {q["id"]: [r for r in pools[q["id"]]
                      if r not in data[str(q["id"])]["judgments"]] for q in queries}
    total_todo = sum(len(v) for v in todo.values())

    if cmd == "summary":
        print_summary(queries, data, rankings, subset_refs, sizes)
        return
    if cmd == "pools":
        print(f"{len(rankings['full'])} systems. Items per query: min {min(map(len, pools.values()))}, "
              f"max {max(map(len, pools.values()))}, "
              f"average {sum(map(len, pools.values())) / len(pools):.1f}")
        print(f"Total pooled: {sum(map(len, pools.values()))}, still to judge: {total_todo}")
        print("\nStill to judge for each table (datasets in its top-10s, not yet judged):")
        for t in TABLES:
            n = sum(len(needed_refs(rankings, t, q["id"]) - set(data[str(q["id"])]["judgments"]))
                    for q in queries)
            print(f"  {t:<12}{sizes[t]:>5} datasets   {n:>4} to judge")
        return

    print(f"{total_todo} results left to judge across "
          f"{sum(1 for v in todo.values() if v)} queries.")
    print("\n" + SCALE)
    for q in queries:
        qid = q["id"]
        if not todo[qid]:
            continue
        entry = data[str(qid)]
        print("\n" + "=" * 70)
        print(f"Query {qid}/{len(queries)} [{q['level']}]: {q['query']}")
        print(f"Narrative: {q['narrative']}")
        print(f"{len(todo[qid])} of {len(pools[qid])} results left for this query.")
        for ref in todo[qid]:
            print(f"\n[{qid}/{len(queries)}: {q['query']}]", end="")
            show_card(by_ref[ref])
            ans = input("score (0-3, Enter = 0, q = stop): ").strip().lower()
            if ans == "q":
                save_judgments(data)
                print("\nStopped. Progress saved; run again to continue.")
                return
            entry["judgments"][ref] = int(ans) if ans in {"0", "1", "2", "3"} else 0
            save_judgments(data)
        print("\nQuery done.")

    print("\nAll queries judged. Run with 'summary' for results.")


if __name__ == "__main__":
    main()