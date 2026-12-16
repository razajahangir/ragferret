import pytest

from rag_service.search.rrf import ReciprocalRankFusion


def test_items_in_both_lists_win():
    fused = ReciprocalRankFusion(k=60).fuse({"vector": [1, 2, 3], "keyword": [3, 4, 1]}, limit=10)
    assert [f.key for f in fused] == [1, 3, 2, 4]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[0].ranks == {"vector": 1, "keyword": 3}
    assert fused[2].ranks == {"vector": 2}


def test_ties_are_deterministic():
    # 10 and 20 have identical scores (rank 1 in one list each); first-seen order breaks the tie
    fused = ReciprocalRankFusion().fuse({"vector": [10], "keyword": [20]}, limit=5)
    assert [f.key for f in fused] == [10, 20]
    assert fused[0].score == fused[1].score
    # same score, better single rank wins: 5 = 1/62+1/62 ... vs 6 = 1/61+1/63 (slightly higher)
    fused = ReciprocalRankFusion().fuse({"a": [6, 5], "b": [9, 5, 6]}, limit=5)
    assert [f.key for f in fused][:2] == [6, 5]


def test_one_list_empty_or_missing():
    rrf = ReciprocalRankFusion()
    assert [f.key for f in rrf.fuse({"vector": [7, 8], "keyword": []}, 10)] == [7, 8]
    assert [f.key for f in rrf.fuse({"vector": [7, 8]}, 10)] == [7, 8]
    assert rrf.fuse({}, 10) == []
    assert rrf.fuse({"vector": [], "keyword": []}, 10) == []


def test_limit_and_duplicates_within_a_list():
    rrf = ReciprocalRankFusion()
    fused = rrf.fuse({"vector": [1, 1, 2]}, limit=1)
    assert [(f.key, f.ranks) for f in fused] == [(1, {"vector": 1})]
    assert rrf.fuse({"vector": [1, 2]}, limit=0) == []


def test_invalid_k():
    with pytest.raises(ValueError):
        ReciprocalRankFusion(k=0)
