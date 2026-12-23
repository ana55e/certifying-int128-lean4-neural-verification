"""
Download official VNN-COMP 2021 ACAS Xu benchmark suite (45 ONNX networks, 10 VNNLIB specs, instances CSV).
"""
# The case list is benchmarks/acasxu/acasxu_instances.csv.
import csv
import os
import urllib.request
import onnx

BASE_URL = "https://raw.githubusercontent.com/VNN-COMP/vnncomp2021/main/benchmarks/acasxu"
DEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmarks", "acasxu")


def download_file(url: str, dest: str):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return True


def main():
    os.makedirs(DEST_DIR, exist_ok=True)
    inst_csv = os.path.join(DEST_DIR, "acasxu_instances.csv")
    download_file(f"{BASE_URL}/acasxu_instances.csv", inst_csv)

    downloaded_onnx = 0
    for i in range(1, 6):
        for j in range(1, 10):
            fname = f"ACASXU_run2a_{i}_{j}_batch_2000.onnx"
            dest = os.path.join(DEST_DIR, fname)
            if download_file(f"{BASE_URL}/{fname}", dest):
                downloaded_onnx += 1
            # Validate ONNX load
            m = onnx.load(dest)
            assert len(m.graph.node) > 0

    downloaded_vnn = 0
    for k in range(1, 11):
        fname = f"prop_{k}.vnnlib"
        dest = os.path.join(DEST_DIR, fname)
        if download_file(f"{BASE_URL}/{fname}", dest):
            downloaded_vnn += 1
        assert os.path.getsize(dest) > 0

    with open(inst_csv, "r", encoding="utf-8") as f:
        rows = [line.strip().split(",") for line in f if line.strip()]

    print(f"ACAS Xu setup verified in {DEST_DIR}:")
    print(f"  45 ONNX models verified (newly downloaded: {downloaded_onnx})")
    print(f"  10 VNNLIB properties verified (newly downloaded: {downloaded_vnn})")
    print(f"  Instances CSV rows: {len(rows)}")
    assert len(rows) == 186, f"Expected 186 instances, got {len(rows)}"


if __name__ == "__main__":
    main()
