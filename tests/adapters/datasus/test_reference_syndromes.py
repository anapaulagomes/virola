import polars as pl

from vir.adapters.datasus.reference_syndromes import (
    match_reference_codes,
    presence_matrix,
)


def _assignments(rows: list[tuple[str, str, int]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["code", "code_type", "cluster_id"], orient="row")


def _anchor(rows: list[tuple[str, str]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["code", "code_type"], orient="row")


def test_cid10_reference_matches_every_code_in_its_category():
    anchor = _anchor([("A90", "cid10")])
    assignments = _assignments([("A90", "cid10", 1), ("A920", "cid10", 1), ("A909", "cid10", 2)])

    matched = match_reference_codes(anchor, assignments)

    assert sorted(matched["code"].to_list()) == ["A90", "A909"]


def test_ciap2_reference_matches_only_the_exact_code():
    anchor = _anchor([("A77", "ciap2")])
    assignments = _assignments([("A77", "ciap2", 1), ("A771", "cid10", 1), ("A77", "cid10", 1)])

    matched = match_reference_codes(anchor, assignments)

    assert matched.select("code", "code_type").rows() == [("A77", "ciap2")]


def test_same_code_in_two_terminologies_gives_two_rows_with_their_type():
    anchor = _anchor([("A77", "ciap2")])
    assignments = {"Salvador": _assignments([("A77", "ciap2", 1), ("A77", "cid10", 1)])}

    matrix = presence_matrix(anchor, assignments, threshold_fraction=0.2)

    assert matrix.rows() == [("A77", "ciap2", "X", "X"), ("A77", "cid10", "", "X")]


def test_rows_are_anchor_order_then_expanded_reference_then_other_codes():
    anchor = _anchor([("A92", "cid10"), ("A77", "ciap2")])
    assignments = {
        "Salvador": _assignments(
            [("R50", "cid10", 1), ("A77", "ciap2", 1), ("A920", "cid10", 1), ("D695", "cid10", 1)]
        )
    }

    matrix = presence_matrix(anchor, assignments, threshold_fraction=0.2)

    assert matrix.select("code", "code_type", "REFERENCE").rows() == [
        ("A92", "cid10", "X"),
        ("A77", "ciap2", "X"),
        ("A920", "cid10", "X"),
        ("D695", "cid10", ""),
        ("R50", "cid10", ""),
    ]


def test_only_coherent_clusters_become_columns_dominant_first():
    anchor = _anchor([("A90", "cid10"), ("A91", "cid10"), ("A77", "ciap2")])
    assignments = {
        "Bauru": _assignments(
            [
                ("A77", "ciap2", 3),
                ("A90", "cid10", 5),
                ("A91", "cid10", 5),
                ("A910", "cid10", 7),
                *[(f"Z{number:02}", "cid10", 7) for number in range(9)],
            ]
        ),
        "Caucaia": _assignments([("R51", "cid10", 1)]),
    }

    matrix = presence_matrix(anchor, assignments, threshold_fraction=0.2)

    assert matrix.columns == [
        "code",
        "code_type",
        "REFERENCE",
        "Bauru / cluster 5",
        "Bauru / cluster 3",
    ]
