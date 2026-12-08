import json
import math

from safetransfer.run import done_ids, forget
from safetransfer.train import label_entropy


def test_label_entropy_is_the_loss_of_predicting_the_prior():
    assert math.isclose(label_entropy([0, 1]), math.log(2))
    p = 0.25
    assert math.isclose(label_entropy([1, 0, 0, 0]), -(p * math.log(p) + (1 - p) * math.log(1 - p)))
    assert label_entropy([0, 0, 0]) == 0.0


def test_forget_removes_only_matching_runs_and_keeps_a_backup(tmp_path):
    ids = ["en_zeroshot__xlmr__olid__lhsab__k0__s0", "en_zeroshot__xlmr__olid__lhsab__k0__s1",
           "ar_fewshot__marbert__none__lhsab__k100__s0"]
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps({"run_id": i}) + "\n" for i in ids), encoding="utf-8")

    dropped = forget(tmp_path, ["en_*__xlmr__olid__*__s0"])

    assert dropped == [ids[0]]
    assert done_ids(tmp_path) == set(ids[1:])
    assert (tmp_path / "runs.jsonl.bak").read_text(encoding="utf-8").count("run_id") == 3
    assert forget(tmp_path, ["nothing*"]) == []
