import os
import json
import time
import heapq
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

RESUME_PATH = os.path.join(DATA_DIR, "Resume.csv")
JOBS_PATH = os.path.join(DATA_DIR, "jobs.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CPU_COST_PER_HOUR = 0.05
TOP_K = 10
CANDIDATES_TO_PROCESS = 100


def load_data():
    if not os.path.exists(RESUME_PATH):
        raise FileNotFoundError(
            f"Resume dataset not found: {RESUME_PATH}"
        )

    if not os.path.exists(JOBS_PATH):
        raise FileNotFoundError(
            f"Jobs dataset not found: {JOBS_PATH}"
        )

    resumes = pd.read_csv(RESUME_PATH)
    jobs = pd.read_csv(JOBS_PATH)

    return resumes, jobs


def text_from_row(row):
    return " ".join(
        str(value)
        for value in row.values
        if pd.notna(value)
    )


def tokenize(text):
    return set(text.lower().split())


def similarity_score(resume_tokens, job_tokens):
    if not resume_tokens or not job_tokens:
        return 0.0

    intersection = len(
        resume_tokens.intersection(job_tokens)
    )

    union = len(
        resume_tokens.union(job_tokens)
    )

    if union == 0:
        return 0.0

    return intersection / union


def build_cache(resumes, jobs):
    resume_cache = {}
    job_cache = {}

    for index, resume in resumes.iterrows():
        resume_cache[index] = tokenize(
            text_from_row(resume)
        )

    for index, job in jobs.iterrows():
        job_cache[index] = tokenize(
            text_from_row(job)
        )

    return resume_cache, job_cache


def generate_shortlist(
    resume_tokens,
    job_cache,
    top_k=10
):
    ranked_jobs = []

    for job_index, job_tokens in job_cache.items():
        score = similarity_score(
            resume_tokens,
            job_tokens
        )

        ranked_jobs.append(
            (score, job_index)
        )

    top_jobs = heapq.nlargest(
        top_k,
        ranked_jobs,
        key=lambda item: item[0]
    )

    return top_jobs


def calculate_cost(seconds):
    hours = seconds / 3600

    return hours * CPU_COST_PER_HOUR


def main():
    print("=" * 78)
    print("PLACEMUX PHASE 3 - TASK 21")
    print("SHORTLIST COST ANALYSIS")
    print("=" * 78)

    print("\n[1] Loading real datasets")

    resumes, jobs = load_data()

    print(
        f"Resume records: {len(resumes)}"
    )

    print(
        f"Job records: {len(jobs)}"
    )

    print(
        f"Candidates evaluated: "
        f"{CANDIDATES_TO_PROCESS}"
    )

    print(
        f"Shortlist size: "
        f"Top-{TOP_K}"
    )

    print("\n[2] Building reusable feature cache")

    cache_start = time.perf_counter()

    resume_cache, job_cache = build_cache(
        resumes,
        jobs
    )

    cache_time = (
        time.perf_counter() - cache_start
    )

    print(
        f"Cache preparation time: "
        f"{cache_time:.6f} seconds"
    )

    print("\n[3] Generating Top-K shortlists")

    shortlist_start = time.perf_counter()

    shortlists = []

    candidates = min(
        CANDIDATES_TO_PROCESS,
        len(resumes)
    )

    for i in range(candidates):
        resume_index = resumes.index[i]

        shortlist = generate_shortlist(
            resume_cache[resume_index],
            job_cache,
            TOP_K
        )

        shortlists.append(
            {
                "resume_index": resume_index,
                "shortlist": shortlist
            }
        )

    shortlist_seconds = (
        time.perf_counter() - shortlist_start
    )

    total_shortlists = len(
        shortlists
    )

    total_cost = calculate_cost(
        shortlist_seconds
    )

    if total_shortlists > 0:
        cost_per_shortlist = (
            total_cost / total_shortlists
        )
    else:
        cost_per_shortlist = 0.0

    cost_per_1000_shortlists = (
        cost_per_shortlist * 1000
    )

    print(
        f"Shortlists generated: "
        f"{total_shortlists}"
    )

    print(
        f"Shortlist generation time: "
        f"{shortlist_seconds:.6f} seconds"
    )

    print(
        f"Average shortlist latency: "
        f"{(shortlist_seconds / total_shortlists) * 1000:.6f} ms"
    )

    print("\n[4] Shortlist economics")

    print(
        f"Cost per shortlist: "
        f"${cost_per_shortlist:.10f}"
    )

    print(
        f"Cost per 1,000 shortlists: "
        f"${cost_per_1000_shortlists:.10f}"
    )

    print("\n[5] Shortlist validation")

    valid_shortlists = all(
        len(item["shortlist"]) == TOP_K
        for item in shortlists
    )

    print(
        f"Top-K size validation: "
        f"{'PASS' if valid_shortlists else 'FAIL'}"
    )

    first_shortlist = shortlists[0]["shortlist"]

    print(
        f"Example shortlist size: "
        f"{len(first_shortlist)}"
    )

    print(
        "Example top scores:"
    )

    for rank, item in enumerate(
        first_shortlist,
        start=1
    ):
        score, job_index = item

        print(
            f"  Rank {rank}: "
            f"Job index={job_index}, "
            f"score={score:.6f}"
        )

    status = (
        "PASS"
        if valid_shortlists
        else "FAIL"
    )

    result = {
        "task": "Task 21 - Cost Optimization & FinOps",
        "shortlist": {
            "candidates_processed": candidates,
            "jobs_available": len(jobs),
            "top_k": TOP_K,
            "shortlists_generated": total_shortlists,
            "generation_seconds": shortlist_seconds,
            "average_latency_ms": (
                shortlist_seconds /
                total_shortlists *
                1000
            ),
            "cost_per_shortlist": cost_per_shortlist,
            "cost_per_1000_shortlists": (
                cost_per_1000_shortlists
            )
        },
        "cache": {
            "resume_entries": len(resume_cache),
            "job_entries": len(job_cache),
            "preparation_seconds": cache_time
        },
        "validation": {
            "top_k_valid": valid_shortlists
        },
        "status": status
    }

    output_path = os.path.join(
        OUTPUT_DIR,
        "task21_shortlist_cost.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            result,
            file,
            indent=2
        )

    print("\n[6] Shortlist economics saved")

    print(output_path)

    print("\nTASK 21 SHORTLIST COST ANALYSIS COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    main()