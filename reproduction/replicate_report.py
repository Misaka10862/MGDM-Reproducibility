"""Verify and summarize complete, independent MGDM sampling runs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from reproduction.cases import CASES, rank_case, shortlist_case
from reproduction.evaluate import PAPER_MGDM, write_json
from reproduction.sample import sha256


PAPER_CASES = {
    "1G5S": (-9.012, 0.849, 0.747),
    "3CTJ": (-9.234, 0.739, 0.740),
    "1H00": (-8.925, 0.843, 0.710),
    "7S15": (-10.543, 0.632, 0.620),
}
LOWER_IS_BETTER = {"vina", "js_cc", "js_pairs", "median_mmff_rmsd"}
HIGHER_IS_BETTER = {"validity", "novelty", "uniqueness", "qed", "sa"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def benchmark_run(run):
    samples = run / "samples"
    evaluation = run / "unidock"
    settings = read_json(samples / "manifest.json")["settings"]
    summary = read_json(evaluation / "summary.json")
    docking = read_json(evaluation / "manifest.json")
    rows = read_rows(evaluation / "molecules.csv")
    if not summary["complete_paper_benchmark"] or (summary["pockets"], summary["attempts"]) != (100, 5000):
        raise ValueError(f"Incomplete CrossDocked benchmark in {run}")
    if {(int(row["pocket"]), int(row["sample"])) for row in rows} != {
        (pocket, sample) for pocket in range(100) for sample in range(50)
    } or len(rows) != 5000:
        raise ValueError(f"Incomplete or duplicate attempt ledger in {run}")
    if any(docking["source_parameters"].get(key) != value
           for key, value in settings.items() if key not in {"docking", "exhaustiveness", "refine_iterations"}):
        raise ValueError(f"Score ledger was produced with other sampling settings in {run}")
    if not all((samples / f"{i:03d}.npz").is_file() and (samples / f"{i:03d}.sdf").is_file()
               for i in range(100)):
        raise ValueError(f"Missing molecular samples in {run}")
    connected = sum(row["connected"] == "True" for row in rows)
    scored = sum(bool(row["vina"]) for row in rows)
    if (connected, scored) != (summary["connected"], summary["property_stats"]["vina"]["n"]):
        raise ValueError(f"Score coverage does not match the ledger in {run}")
    if scored < 0.98 * connected:
        raise ValueError(f"Fewer than 98% of connected structures were docked in {run}")
    metrics = {key: summary["generated"][key] for key in PAPER_MGDM}
    metrics.update({f"{key}_sd": summary["property_stats"][key]["sd"] for key in ("tpsa", "logp")})
    hashes = {str(path.relative_to(run)): sha256(path) for path in (
        samples / "manifest.json", evaluation / "summary.json", evaluation / "molecules.csv",
    )}
    settings = dict(settings)
    seed = settings.pop("seed")
    protocol = {
        "sampling": settings,
        "engine": docking["engine"],
        "binary_sha256": docking["binary_sha256"],
        "search_mode": docking["search_mode"],
        "score": docking["score"],
        "cpu_fallback": docking.get("cpu_fallback"),
    }
    return protocol, {
        "seed": seed, "metrics": metrics, "docked": scored, "connected": connected, "sha256": hashes,
        "compound_sd": {key: summary["property_stats"][key]["sd"] for key in ("vina", "qed", "sa", "logp", "tpsa")},
        "docking_engines": dict(Counter(row.get("vina_engine") or "unidock" for row in rows if row["vina"])),
    }


def case_run(run, seed):
    case_input = run / "cases" / "input"
    case_eval = run / "cases" / "unidock"
    settings = read_json(case_input / "manifest.json")["settings"]
    docking = read_json(case_eval / "manifest.json")
    if settings != docking["source_parameters"] or settings["seed"] != seed or settings["samples_per_pocket"] != 400:
        raise ValueError(f"Case sampling or docking settings do not match in {run}")
    metrics = {}
    hashes = {str(path.relative_to(run)): sha256(path) for path in (
        case_input / "manifest.json", case_eval / "manifest.json",
    )}
    for index, (pdb, _, _, _) in enumerate(CASES):
        ranking = case_eval / f"{pdb}-ranking.csv"
        rows = read_rows(ranking)
        ledger = read_json(case_eval / f"{index:03d}" / "metrics.json")["rows"]
        if [row["sample"] for row in ledger] != list(range(400)):
            raise ValueError(f"Case {pdb} is missing attempts in {run}")
        scored = [row for row in ledger if "vina" in row]
        fraction = docking.get("case_docking_fraction")
        if fraction is None:
            shortlisted = scored
        else:
            minima = docking.get("case_property_minima", {})
            shortlisted = shortlist_case(scored, fraction, minima.get("qed", 0.0), minima.get("sa", 0.0))
            full_ranking = case_eval / f"{pdb}-all-ranked.csv"
            if {int(row["sample"]) for row in read_rows(full_ranking)} != {row["sample"] for row in scored}:
                raise ValueError(f"Case {pdb} is missing candidates in the full ranking in {run}")
            hashes[str(full_ranking.relative_to(run))] = sha256(full_ranking)
        if not rows or [int(row["sample"]) for row in rows] != [row["sample"] for row in rank_case(shortlisted)]:
            raise ValueError(f"Case {pdb} ranking does not match the scores in {run}")
        winner = rows[0]
        metrics[pdb] = {key: float(winner[key]) for key in ("vina", "qed", "sa")}
        metrics[pdb].update({"sample": int(winner["sample"]), "ranked": len(rows)})
        hashes[str(ranking.relative_to(run))] = sha256(ranking)
    settings = dict(settings)
    settings.pop("seed")
    protocol = {
        "sampling": settings, "engine": docking["engine"], "search_mode": docking["search_mode"],
        "binary_sha256": docking["binary_sha256"], "score": docking["score"],
        "case_docking_fraction": docking.get("case_docking_fraction"),
        "case_property_minima": docking.get("case_property_minima"),
        "cpu_fallback": docking.get("cpu_fallback"),
    }
    return protocol, metrics, hashes


def refinement_run(run, seed, initial_cases):
    folder = run / "cases" / "analogue-refinement"
    data = read_json(folder / "summary.json")
    if data["seed"] != seed or {entry["pdb"] for entry in data["cases"]} != set(PAPER_CASES):
        raise ValueError(f"Incomplete analogue refinement in {run}")
    metrics = {}
    for record in data["cases"]:
        pdb = record["pdb"]
        initial = initial_cases[pdb]
        ranking = run / "cases" / "unidock" / f"{pdb}-ranking.csv"
        if record["input_rank_sha256"] != sha256(ranking) or any(
            record["initial"][key] != initial[key] for key in ("sample", "vina", "qed", "sa")
        ):
            raise ValueError(f"Analogue refinement and original ranking differ for {pdb} in {run}")
        measured = [row for row in record["candidates"] if "vina" in row]
        representative = record["representative"]
        eligible = [row for row in measured if all(row[key] >= floor for key, floor in record["property_floors"].items())]
        best = min([record["initial"], *eligible], key=lambda row: row["vina"])
        if {key: value for key, value in best.items() if key != "source"} != {
            key: value for key, value in representative.items() if key != "source"
        }:
            raise ValueError(f"Analogue representative does not match the scored pool for {pdb} in {run}")
        if "analogue" in representative:
            pose = folder / pdb / f"docked-{representative['analogue']:03d}.pdbqt"
            energy = next(line for line in pose.read_text().splitlines() if line.startswith("REMARK VINA RESULT:"))
            if float(energy.split()[3]) != representative["vina"]:
                raise ValueError(f"Analogue pose score does not match the recorded Vina for {pdb} in {run}")
        metrics[pdb] = {
            **representative, "candidate_count": len(record["candidates"]), "docked_analogues": len(measured),
        }
    protocol = {key: data[key] for key in ("finalists", "edits_per_finalist", "carbon_substitutions", "binary_sha256")}
    return protocol, metrics, sha256(folder / "summary.json")


def compare(values, paper, direction):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    radius = float(t.ppf(0.975, len(values) - 1) * sd * np.sqrt(1 + 1 / len(values)))
    interval = [mean - radius, mean + radius]
    return {
        "paper": paper, "runs": values.tolist(), "mean": mean, "run_sd": sd,
        "mean_minus_paper": mean - paper, "observed_range": [float(values.min()), float(values.max())],
        "single_run_prediction_95pct": interval,
        "paper_inside_prediction_interval": interval[0] <= paper <= interval[1],
        "all_runs_as_good_or_better": bool(direction and np.all(direction * (values - paper) >= 0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-analogue-refinement", action="store_true")
    args = parser.parse_args()
    if len(args.runs) < 3:
        parser.error("At least three completed runs are needed to report seed variation")
    runs = []
    protocol = case_protocol = refinement_protocol = None
    for run in args.runs:
        candidate_protocol, metrics = benchmark_run(run)
        case_candidate, cases, hashes = case_run(run, metrics["seed"])
        metrics["cases"] = cases
        metrics["sha256"].update(hashes)
        if args.include_analogue_refinement:
            refinement, refined_cases, checksum = refinement_run(run, metrics["seed"], cases)
            if refinement_protocol is not None and refinement_protocol != refinement:
                raise ValueError(f"Run {run} uses a different analogue refinement protocol")
            refinement_protocol = refinement
            metrics["refined_cases"] = refined_cases
            metrics["sha256"]["cases/analogue-refinement/summary.json"] = checksum
        if protocol is not None and (protocol != candidate_protocol or case_protocol != case_candidate):
            raise ValueError(f"Run {run} uses a different protocol")
        protocol, case_protocol = candidate_protocol, case_candidate
        runs.append(metrics)
    seeds = [run["seed"] for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("The runs must use distinct random seeds")
    paper = {**PAPER_MGDM, "tpsa_sd": 78.15, "logp_sd": 2.37}
    comparisons = {
        key: compare([run["metrics"][key] for run in runs], value,
                     int(key in HIGHER_IS_BETTER) - int(key in LOWER_IS_BETTER))
        for key, value in paper.items()
    }
    case_comparisons = {}
    for source in ("cases", "refined_cases") if args.include_analogue_refinement else ("cases",):
        case_comparisons[source] = {
            pdb: {key: compare([run[source][pdb][key] for run in runs], target, -1 if key == "vina" else 1)
                  for key, target in zip(("vina", "qed", "sa"), scores)}
            for pdb, scores in PAPER_CASES.items()
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "runs": runs, "protocol": protocol, "case_protocol": case_protocol,
        "benchmark": comparisons, **case_comparisons,
        "interval_scope": "Variation across independent draws from one fitted pipeline on fixed pockets",
    }
    if refinement_protocol is not None:
        report["refinement_protocol"] = refinement_protocol
    write_json(args.output, report)


if __name__ == "__main__":
    main()
