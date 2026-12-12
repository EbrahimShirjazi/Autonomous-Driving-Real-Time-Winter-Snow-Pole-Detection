from pathlib import Path
import csv
import re
import json

ROOT = Path(__file__).resolve().parent
VERSIONS = [ROOT / f"version{i}" for i in range(1, 5)]

def classify(path_text):
    s = path_text.lower().replace("\\", "/")

    # Dataset
    if "iphone" in s:
        dataset = "iPhone"
    elif re.search(r"(^|[/_-])v1([/_\-.]|$)", s):
        dataset = "V1"
    else:
        dataset = "unknown"

    # Model
    if "rtdetr" in s or "rt-detr" in s:
        model = "RT-DETR"
    elif "yolo" in s:
        model = "YOLO"
    else:
        model = "unknown"

    return dataset, model


def number(value):
    try:
        return float(str(value).strip())
    except:
        return None


def find_column(headers, keywords):
    for h in headers:
        clean = h.lower().replace(" ", "")
        if all(k in clean for k in keywords):
            return h
    return None


def inspect_results_csv(path):
    results = []

    try:
        with path.open("r", encoding="utf-8-sig", errors="ignore", newline="") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []

            # Ultralytics commonly uses:
            # metrics/mAP50(B)
            # metrics/mAP50-95(B)
            # metrics/precision(B)
            # metrics/recall(B)
            map5095_col = next(
                (h for h in headers if "map50-95" in h.lower()), None
            )
            map50_col = next(
                (h for h in headers if "map50(" in h.lower() or h.lower().endswith("map50")), None
            )
            precision_col = next(
                (h for h in headers if "precision" in h.lower()), None
            )
            recall_col = next(
                (h for h in headers if "recall" in h.lower()), None
            )
            epoch_col = next(
                (h for h in headers if h.lower().strip() == "epoch"), None
            )

            for row in reader:
                m = number(row.get(map5095_col)) if map5095_col else None
                if m is None:
                    continue

                results.append({
                    "epoch": number(row.get(epoch_col)) if epoch_col else None,
                    "mAP50-95": m,
                    "mAP50": number(row.get(map50_col)) if map50_col else None,
                    "precision": number(row.get(precision_col)) if precision_col else None,
                    "recall": number(row.get(recall_col)) if recall_col else None,
                })

    except Exception as e:
        return [], f"ERROR: {e}"

    return results, None


def inspect_all():
    rows = []
    csv_files = []

    for version_dir in VERSIONS:
        if not version_dir.exists():
            print(f"[WARNING] Missing {version_dir}")
            continue

        for path in version_dir.rglob("*"):
            if not path.is_file():
                continue

            # Focus first on actual training-result CSV files.
            if path.name.lower() == "results.csv":
                csv_files.append(path)

    print(f"Found {len(csv_files)} results.csv files.\n")

    for path in csv_files:
        metrics, error = inspect_results_csv(path)

        if error:
            print(f"[ERROR] {path}: {error}")
            continue

        if not metrics:
            print(f"[NO METRICS] {path}")
            continue

        best = max(metrics, key=lambda x: x["mAP50-95"])
        dataset, model = classify(str(path))

        rows.append({
            "version": path.parts[-2] if len(path.parts) >= 2 else "unknown",
            "dataset": dataset,
            "model": model,
            "best_epoch": best["epoch"],
            "mAP50-95": best["mAP50-95"],
            "mAP50": best["mAP50"],
            "precision": best["precision"],
            "recall": best["recall"],
            "source": str(path.relative_to(ROOT)),
        })

    return rows, csv_files


def make_inventory():
    output = ROOT / "project_structure.txt"

    with output.open("w", encoding="utf-8") as f:
        for version_dir in VERSIONS:
            if not version_dir.exists():
                continue

            f.write("\n" + "=" * 100 + "\n")
            f.write(version_dir.name + "\n")
            f.write("=" * 100 + "\n")

            for path in sorted(version_dir.rglob("*")):
                if path.is_file():
                    try:
                        size_mb = path.stat().st_size / (1024 * 1024)
                    except:
                        size_mb = -1
                    f.write(
                        f"{path.relative_to(ROOT)} | {size_mb:.2f} MB\n"
                    )

    return output


def main():
    print("=" * 90)
    print("SNOW POLE PROJECT - VERSION / MODEL / DATASET ANALYZER")
    print("=" * 90)
    print()

    rows, csv_files = inspect_all()

    if rows:
        rows.sort(key=lambda x: x["mAP50-95"], reverse=True)

        print("\n" + "-" * 90)
        print(
            f"{'Version':<10} {'Dataset':<10} {'Model':<10} "
            f"{'mAP50-95':<12} {'mAP50':<10} {'Prec.':<10} {'Recall':<10}"
        )
        print("-" * 90)

        for r in rows:
            print(
                f"{r['version']:<10} "
                f"{r['dataset']:<10} "
                f"{r['model']:<10} "
                f"{r['mAP50-95']:<12.4f} "
                f"{str(r['mAP50']):<10} "
                f"{str(r['precision']):<10} "
                f"{str(r['recall']):<10}"
            )

        print("-" * 90)
        print("\nBEST RESULT:")
        best = rows[0]
        print(f"Version : {best['version']}")
        print(f"Dataset : {best['dataset']}")
        print(f"Model   : {best['model']}")
        print(f"Epoch   : {best['best_epoch']}")
        print(f"mAP50-95: {best['mAP50-95']}")
        print(f"mAP50   : {best['mAP50']}")
        print(f"Precision: {best['precision']}")
        print(f"Recall  : {best['recall']}")
        print(f"Source  : {best['source']}")

        out_csv = ROOT / "experiment_comparison.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        print(f"\nSaved: {out_csv}")

    else:
        print("No usable results.csv files were found.")
        print("We need to inspect the actual project structure next.")

    structure = make_inventory()
    print(f"Saved: {structure}")

    print("\nDONE.")
    print("Send me the output above.")
    print("If the dataset/model names are 'unknown', that is OK;")
    print("we will use the paths/config files to identify them exactly.")


if __name__ == "__main__":
    main()
