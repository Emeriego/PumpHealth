import numpy as np
import pytest

from pumphealth.config import LABELS, TARGET
from pumphealth.modeling import FINAL_MODEL, candidates
from pumphealth.predict import predict
from pumphealth.train import encode_target, evaluate, inspection_gain, split


@pytest.fixture
def trained(labelled):
    train, test = split(labelled)
    return candidates(n_jobs=1)[FINAL_MODEL].fit(train, encode_target(train)), test


def test_class_codes_match_label_names(trained):
    # The first version showed "functional" pumps as "non functional" in the single-pump form.
    model, test = trained
    dry = test[test["quantity"] == "dry"]
    assert (predict(dry, model)["prediction"] == "non functional").all()


def test_probabilities_add_up_to_one(trained):
    model, test = trained
    result = predict(test, model)
    assert np.allclose(result.filter(like="p_").sum(axis=1), 1)
    assert result.index.equals(test.index)


def test_one_pump_gets_the_same_answer_alone_or_in_a_list(trained):
    model, test = trained
    together = predict(test, model).filter(like="p_")
    alone = predict(test.iloc[[3]], model).filter(like="p_")
    np.testing.assert_allclose(alone.iloc[0], together.iloc[3], rtol=1e-5)


def test_new_values_and_empty_cells_do_not_break_it(trained):
    model, test = trained
    odd = test.head(2).astype(object)
    odd.loc[:, ["funder", "lga", "extraction_type"]] = "never seen before"
    odd.loc[:, ["population", "basin", "permit"]] = None
    assert len(predict(odd, model)) == 2


def test_evaluation_counts_every_pump(trained):
    model, test = trained
    result = evaluate(model, test)
    assert np.sum(result["confusion_matrix"]) == len(test)
    assert result["accuracy"] > 0.8


def test_inspection_gain_visits_the_riskiest_pumps_first(labelled):
    ten = labelled[labelled["quantity"] != "dry"].head(10).assign(**{TARGET: [LABELS[2]] * 2 + [LABELS[0]] * 8})
    probabilities = np.array([[0.1, 0, 0.9]] * 2 + [[0.9, 0, 0.1]] * 8)
    row = inspection_gain(ten, probabilities, shares=(0.2,))[0]
    assert (row["hit_rate"], row["hit_rate_random"], row["share_of_problems_found"]) == (1, 0.2, 1)
