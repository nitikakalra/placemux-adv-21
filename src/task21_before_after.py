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
CANDIDATES_TO_PROCESS = 100
TOP_K = 10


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


def baseline_shortlist(resume, jobs):
    resume_text = text_from_row(resume)
    resume_tokens = tokenize(resume_text)

    ranked_jobs = []

    for job_index, job in jobs.iterrows():
        job_text = text_from_row(job)
        job_tokens = tokenize(job_text)

        score = similarity_score(
            resume_tokens,
            job_tokens
        )

        ranked_jobs.append(
            (score, job_index)
        )

    return heapq.nlargest(
        TOP_K,
        ranked_jobs,
        key=lambda item: item[0]
    )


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


def optimized_shortlist(
    resume_tokens,
    job_cache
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

    return heapq.nlargest(
        TOP_K,
        ranked_jobs,
        key=lambda item: item[0]
    )


def calculate_cost(seconds):
    return (
        seconds / 3600
    ) * CPU_COST_PER_HOUR


def compare_shortlists(
    baseline,
    optimized
):
    baseline_jobs = [
        item[1]
        for item in baseline
    ]

    optimized_jobs = [
        item[1]
        for item in optimized
    ]

    ranking_identical = (
        baseline_jobs == optimized_jobs
    )

    score_differences = []

    for baseline_item, optimized_item in zip(
        baseline,
        optimized
    ):
        baseline_score = baseline_item[0]
        optimized_score = optimized_item[0]

        score_differences.append(
            abs(
                baseline_score -
                optimized_score
            )
        )

    max_score_difference = (
        max(score_differences)
        if score_differences
        else 0.0
    )

    average_score_difference = (
        sum(score_differences) /
        len(score_differences)
        if score_differences
        else 0.0
    )

    return {
        "ranking_identical": ranking_identical,
        "max_score_difference": max_score_difference,
        "average_score_difference": (
            average_score_difference
        )
    }


def main():
    print("=" * 78)
    print("PLACEMUX PHASE 3 - TASK 21")
    print("BEFORE / AFTER COST WITH QUALITY HELD CONSTANT")
    print("=" * 78)

    print("\n[1] Loading real PlaceMux datasets")

    resumes, jobs = load_data()

    candidates = min(
        CANDIDATES_TO_PROCESS,
        len(resumes)
    )

    print(
        f"Resume records: {len(resumes)}"
    )

    print(
        f"Job records: {len(jobs)}"
    )

    print(
        f"Candidates benchmarked: {candidates}"
    )

    print(
        f"Shortlist size: Top-{TOP_K}"
    )

    print("\n[2] Running baseline shortlist generation")

    baseline_start = time.perf_counter()

    baseline_shortlists = []

    for i in range(candidates):
        resume = resumes.iloc[i]

        shortlist = baseline_shortlist(
            resume,
            jobs
        )

        baseline_shortlists.append(
            shortlist
        )

    baseline_seconds = (
        time.perf_counter() -
        baseline_start
    )

    baseline_cost = calculate_cost(
        baseline_seconds
    )

    baseline_cost_per_shortlist = (
        baseline_cost / candidates
    )

    baseline_cost_per_1000 = (
        baseline_cost_per_shortlist *
        1000
    )

    baseline_latency_ms = (
        baseline_seconds /
        candidates *
        1000
    )

    print(
        f"Baseline generation time: "
        f"{baseline_seconds:.6f} seconds"
    )

    print(
        f"Baseline average latency: "
        f"{baseline_latency_ms:.6f} ms"
    )

    print(
        f"Baseline cost / shortlist: "
        f"${baseline_cost_per_shortlist:.10f}"
    )

    print(
        f"Baseline cost / 1,000 shortlists: "
        f"${baseline_cost_per_1000:.10f}"
    )

    print("\n[3] Building optimized feature cache")

    cache_start = time.perf_counter()

    resume_cache, job_cache = build_cache(
        resumes,
        jobs
    )

    cache_seconds = (
        time.perf_counter() -
        cache_start
    )

    print(
        f"Cache preparation time: "
        f"{cache_seconds:.6f} seconds"
    )

    print(
        f"Resume cache entries: "
        f"{len(resume_cache)}"
    )

    print(
        f"Job cache entries: "
        f"{len(job_cache)}"
    )

    print("\n[4] Running optimized shortlist generation")

    optimized_start = time.perf_counter()

    optimized_shortlists = []

    for i in range(candidates):
        resume_index = resumes.index[i]

        shortlist = optimized_shortlist(
            resume_cache[resume_index],
            job_cache
        )

        optimized_shortlists.append(
            shortlist
        )

    optimized_seconds = (
        time.perf_counter() -
        optimized_start
    )

    optimized_cost = calculate_cost(
        optimized_seconds
    )

    optimized_cost_per_shortlist = (
        optimized_cost / candidates
    )

    optimized_cost_per_1000 = (
        optimized_cost_per_shortlist *
        1000
    )

    optimized_latency_ms = (
        optimized_seconds /
        candidates *
        1000
    )

    print(
        f"Optimized generation time: "
        f"{optimized_seconds:.6f} seconds"
    )

    print(
        f"Optimized average latency: "
        f"{optimized_latency_ms:.6f} ms"
    )

    print(
        f"Optimized cost / shortlist: "
        f"${optimized_cost_per_shortlist:.10f}"
    )

    print(
        f"Optimized cost / 1,000 shortlists: "
        f"${optimized_cost_per_1000:.10f}"
    )

    print("\n[5] Calculating cost reduction")

    if baseline_cost_per_1000 > 0:
        cost_reduction = (
            (
                baseline_cost_per_1000 -
                optimized_cost_per_1000
            )
            / baseline_cost_per_1000
        ) * 100
    else:
        cost_reduction = 0.0

    latency_reduction = (
        (
            baseline_latency_ms -
            optimized_latency_ms
        )
        / baseline_latency_ms
        * 100
        if baseline_latency_ms > 0
        else 0.0
    )

    print(
        f"Shortlist cost reduction: "
        f"{cost_reduction:.2f}%"
    )

    print(
        f"Latency reduction: "
        f"{latency_reduction:.2f}%"
    )

    print("\n[6] Verifying quality preservation")

    ranking_matches = 0
    all_score_differences = []

    for baseline, optimized in zip(
        baseline_shortlists,
        optimized_shortlists
    ):
        comparison = compare_shortlists(
            baseline,
            optimized
        )

        if comparison["ranking_identical"]:
            ranking_matches += 1

        all_score_differences.append(
            comparison["max_score_difference"]
        )

    ranking_match_rate = (
        ranking_matches /
        candidates
        if candidates > 0
        else 0.0
    )

    maximum_score_difference = (
        max(all_score_differences)
        if all_score_differences
        else 0.0
    )

    quality_preserved = (
        ranking_match_rate == 1.0
        and maximum_score_difference == 0.0
    )

    print(
        f"Identical Top-K rankings: "
        f"{ranking_matches}/{candidates}"
    )

    print(
        f"Ranking match rate: "
        f"{ranking_match_rate * 100:.2f}%"
    )

    print(
        f"Maximum score difference: "
        f"{maximum_score_difference:.10f}"
    )

    print(
        f"Quality preserved: "
        f"{'PASS' if quality_preserved else 'FAIL'}"
    )

    print("\n[7] Accounting for cache preparation")

    optimized_total_seconds = (
        cache_seconds +
        optimized_seconds
    )

    optimized_total_cost = calculate_cost(
        optimized_total_seconds
    )

    optimized_total_cost_per_1000 = (
        optimized_total_cost /
        candidates *
        1000
    )

    total_cost_reduction = (
        (
            baseline_cost_per_1000 -
            optimized_total_cost_per_1000
        )
        / baseline_cost_per_1000
        * 100
        if baseline_cost_per_1000 > 0
        else 0.0
    )

    print(
        f"Optimized total cost / 1,000 "
        f"including cache preparation: "
        f"${optimized_total_cost_per_1000:.10f}"
    )

    print(
        f"Net cost reduction including cache: "
        f"{total_cost_reduction:.2f}%"
    )

    status = (
        "PASS"
        if (
            quality_preserved
            and cost_reduction > 0
            and total_cost_reduction > 0
        )
        else "REVIEW"
    )

    print("\n[8] Final before/after status")

    print(
        f"Status: {status}"
    )

    result = {
        "task": "Task 21 - Cost Optimization & FinOps",
        "benchmark": {
            "candidates": candidates,
            "jobs": len(jobs),
            "top_k": TOP_K
        },
        "baseline": {
            "generation_seconds": baseline_seconds,
            "average_latency_ms": baseline_latency_ms,
            "cost_per_shortlist": (
                baseline_cost_per_shortlist
            ),
            "cost_per_1000_shortlists": (
                baseline_cost_per_1000
            )
        },
        "optimized": {
            "generation_seconds": optimized_seconds,
            "average_latency_ms": optimized_latency_ms,
            "cost_per_shortlist": (
                optimized_cost_per_shortlist
            ),
            "cost_per_1000_shortlists": (
                optimized_cost_per_1000
            )
        },
        "cache": {
            "preparation_seconds": cache_seconds,
            "resume_entries": len(resume_cache),
            "job_entries": len(job_cache)
        },
        "comparison": {
            "shortlist_cost_reduction_percent": (
                cost_reduction
            ),
            "latency_reduction_percent": (
                latency_reduction
            ),
            "optimized_cost_per_1000_including_cache": (
                optimized_total_cost_per_1000
            ),
            "net_cost_reduction_including_cache_percent": (
                total_cost_reduction
            )
        },
        "quality": {
            "ranking_match_rate": ranking_match_rate,
            "identical_rankings": ranking_matches,
            "maximum_score_difference": (
                maximum_score_difference
            ),
            "quality_preserved": quality_preserved
        },
        "status": status
    }

    output_path = os.path.join(
        OUTPUT_DIR,
        "task21_before_after.json"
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

    print("\n[9] Before/after report saved")

    print(output_path)

    print("\nTASK 21 BEFORE/AFTER ANALYSIS COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    main()