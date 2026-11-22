"""Check published Python package advisories and the resolved benchmark environment."""
import argparse
import concurrent.futures
import json
import re
import urllib.request
from pathlib import Path


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(path):
    result = {}
    for line in path.read_text().splitlines():
        line = line.partition("#")[0].strip()
        if not line or line.startswith("--extra-index-url "):
            continue
        if line.startswith("-r "):
            entries = pins(path.parent / line[3:])
        else:
            match = re.fullmatch(r"([\w.-]+)(?:\[[\w,-]+\])?==([\w.+-]+)", line)
            if not match:
                raise ValueError(f"Expected an exact package pin in {path}: {line}")
            entries = {normalized(match[1]): match[2]}
        for name, version in entries.items():
            if name in result:
                raise ValueError(f"Duplicate pin for {name} in {path}")
            result[name] = version
    return result


def advisories(package):
    name, version = package
    # PyPI advisories follow the upstream public version, including for CUDA wheels.
    public = version.partition("+")[0]
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/{public}/json", timeout=30) as response:
        meta = json.load(response)
    return [(name, version, v["id"], v.get("fixed_in", []))
            for v in meta["vulnerabilities"] if not v.get("withdrawn")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--report", type=Path, help="Compare against a pip --report JSON file")
    args = parser.parse_args()
    expected = pins(args.lock)
    if args.report:
        installs = json.loads(args.report.read_text())["install"]
        actual = {normalized(p["metadata"]["name"]): p["metadata"]["version"] for p in installs}
        if expected != actual:
            for name in sorted(expected.keys() | actual.keys()):
                if expected.get(name) != actual.get(name):
                    print(f"{name}: locked={expected.get(name)}, resolved={actual.get(name)}")
            raise SystemExit("Resolver output differs from the checked-in lock")
        print(f"Verified {len(actual)} resolved package versions")
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        findings = [v for group in pool.map(advisories, expected.items()) for v in group]
    for name, version, identifier, fixed in findings:
        print(f"{name} {version}: {identifier}, fixed in {', '.join(fixed) or 'no listed release'}")
    print(f"Checked {len(expected)} public versions against PyPI, {len(findings)} active advisories")
    if findings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
