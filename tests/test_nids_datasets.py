import numpy as np
import pandas as pd
import pytest

from src.data import BOT_IOT_CLASSES, UNSW_NB15_CLASSES, binarize_nids_data
from src.data.bot_iot import load_bot_iot
from src.data.unsw_nb15 import load_unsw_nb15


def _write_unsw(path, rows):
    header = ",".join(
        ["id", "dur", "proto", "service", "state"]
        + [f"f{i}" for i in range(5, 40)]
        + ["ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports",
           "attack_cat", "label"]
    )
    # Rebuild the real 45-column layout: cols 0-4 fixed, 5-38 filler, 39-42 tail.
    cols = ["id", "dur", "proto", "service", "state"] + [f"f{i}" for i in range(5, 39)]
    cols += ["ct_flw_http_mthd", "x1", "x2", "x3", "attack_cat", "label"]
    header = ",".join(cols)
    lines = [header]
    for row in rows:
        lines.append(",".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _unsw_row(label, proto="tcp", service="http", state="INT", flw="Get"):
    row = ["1", "0.5", proto, service, state]
    row += ["1"] * 34  # cols 5..38
    row += [flw, "1", "1", "0", label, "1" if label != "Normal" else "0"]
    return row


def test_unsw_nb15_loader_builds_expected_shapes(tmp_path):
    labels = (["Normal"] * 8 + ["DoS"] * 8 + ["Exploits"] * 4
              + ["Generic"] * 4 + ["Fuzzers"] * 4 + ["Reconnaissance"] * 4
              + ["Analysis"] * 2 + ["Backdoor"] * 2 + ["Shellcode"] * 2 + ["Worms"] * 2)
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    _write_unsw(train, [_unsw_row(l) for l in labels])
    _write_unsw(test, [_unsw_row("Normal"), _unsw_row("DoS")])

    data = load_unsw_nb15(train, test, validation_fraction=0.25, seed=0)

    assert data.X_train.shape[1] == data.X_test.shape[1]
    assert data.y_train.shape == (len(data.y_train_idx), len(UNSW_NB15_CLASSES))
    assert data.classes == UNSW_NB15_CLASSES
    assert set(np.unique(data.y_train_idx)).issubset(set(range(len(UNSW_NB15_CLASSES))))


def test_binarize_unsw(tmp_path):
    labels = ["Normal"] * 10 + ["DoS"] * 10
    path = tmp_path / "data.csv"
    _write_unsw(path, [_unsw_row(l) for l in labels])
    data = load_unsw_nb15(path, path, validation_fraction=0.2, seed=0)
    binary = binarize_nids_data(data, normal_class="Normal")
    assert binary.classes == ("normal", "attack")
    assert binary.y_train.shape[1] == 2
    # The 10 Normal rows of the train file map to class 0 (train + val splits).
    total_normal = int((binary.y_train_idx == 0).sum() + (binary.y_validation_idx == 0).sum())
    assert total_normal == 10


def _write_bot_iot(path, rows):
    cols = ["pkSeqID", "stime", "proto", "saddr", "sport", "daddr", "dport",
            "pkts", "bytes", "dur", "rate", "TnBPSrcIP", "attack", "category", "subcategory"]
    path.write_text(",".join(cols) + "\n" + "\n".join(",".join(r) for r in rows) + "\n")


def _bot_row(category):
    return ["1", "100.0", "tcp", "10.0.0.1", "1234", "10.0.0.2", "80",
            "5", "1000", "0.01", "1.5", "100.0",
            "0" if category == "Normal" else "1", category, "TCP"]


def test_bot_iot_loader(tmp_path):
    rows = [_bot_row("Normal")] * 10 + [_bot_row("DoS")] * 10 + [_bot_row("DDoS")] * 10
    csv_path = tmp_path / "reduced_data_1.csv"
    _write_bot_iot(csv_path, rows)
    data = load_bot_iot(csv_path, max_rows=None, seed=0)
    assert data.classes == BOT_IOT_CLASSES
    assert data.X_train.shape[1] == 7  # kept numeric features
    assert np.isfinite(data.X_train).all()
