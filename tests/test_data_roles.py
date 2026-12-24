"""Who sees which labels in the native engine."""
import numpy as np
import pytest

from rtt.core import api as R


@pytest.fixture(scope="module")
def graph():
    return R.synthetic_graph(n=1200, num_classes=3, num_features=6, seed=7)      # papers of 2014 to 2020


def pools(graph, **settings):
    return R.make_data_roles(graph, R.RTTConfig(nq=16, reserved_nodes=20, **settings), seed=1).pools


def test_the_update_can_learn_from_newer_papers_than_the_network(graph):
    shared, split = pools(graph), pools(graph, update_from_year=2016)
    network = np.union1d(split["inc_train"], split["inc_holdout"])
    assert graph.year[network].max() == 2015 and set(graph.year[split["fit"]]) == {2016, 2017}
    # Together they are the fitting papers, which both share without the option.
    np.testing.assert_array_equal(np.union1d(network, split["fit"]), shared["fit"])
    np.testing.assert_array_equal(np.union1d(shared["inc_train"], shared["inc_holdout"]), shared["fit"])
    for year in (2010, 2030):                                                    # one of the two would learn nothing
        with pytest.raises(R.RTTFailure, match="empty data role"):
            pools(graph, update_from_year=year)


def test_development_share_moves_papers_between_development_and_audit(graph):
    half, tenth = pools(graph), pools(graph, development_share=0.1)
    for share, p in ((0.5, half), (0.1, tenth)):
        assert len(p["dev19"]) == int(share * (len(p["dev19"]) + len(p["final19"])))
        assert not set(p["dev19"]) & set(p["final19"])
    assert set(half["final19"]) < set(tenth["final19"])
    np.testing.assert_array_equal(half["reserved19"], tenth["reserved19"])
