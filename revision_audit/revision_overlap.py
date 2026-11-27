"""Entry- and mapped-protein-level overlap against the supplied CrossDocked split."""
import json
from pathlib import PurePosixPath
import re

import requests

from revision_audit import DATA, OUT, save, split_data

CASE_IDS = ("1G5S", "3CTJ", "1H00", "7S15")
ACCESSIONS = {"P24941": "CDK2", "P43220": "GLP-1R", "P47871": "GCGR",
              "P48546": "GIPR", "O95838": "GLP-2R"}


def receptor_key(path):
    match = re.match(r"([0-9a-zA-Z]{4})_([^_]+)_rec_", PurePosixPath(path).name)
    if match is None:
        return None
    return match[1].upper(), match[2]


def mappings(accession):
    prefix = OUT / f"pdbe-{accession}.json"
    if not prefix.is_file():
        url = f"https://www.ebi.ac.uk/pdbe/api/mappings/best_structures/{accession.lower()}"
        response = requests.get(url, timeout=(10, 35))
        response.raise_for_status()
        prefix.write_text(response.text)
    return json.loads(prefix.read_text())[accession]


def main():
    split = split_data()
    archive_paths = [str(path) for path in DATA.glob("*/*_pocket10.pdb")]
    results = {}
    sources = {label: [pair[0] for pair in pairs] for label, pairs in split.items()}
    sources["filtered_files"] = archive_paths
    mapped_entries = {
        accession: {(entry["pdb_id"].upper(), entry["chain_id"]) for entry in mappings(accession)}
        for accession in ACCESSIONS
    }
    for label, files in sources.items():
        keys = [receptor_key(file) for file in files]
        observed = {key for key in keys if key is not None}
        unmatched = [file for file, key in zip(files, keys, strict=True) if key is None]
        results[label] = dict(receptor_files=len(files), unique_pdb_chains=len(observed),
                              unparsable_count=len(unmatched), unparsable_examples=unmatched[:5])
        results[label]["exact_receptor_ids"] = {
            pdb: sum(key is not None and key[0] == pdb for key in keys) for pdb in CASE_IDS
        }
        results[label]["mapped_chains"] = {
            name: sorted(f"{pdb}:{chain}" for pdb, chain in observed & mapped_entries[acc])
            for acc, name in ACCESSIONS.items()
        }
    save("receptor-overlap", results)


if __name__ == "__main__":
    main()
