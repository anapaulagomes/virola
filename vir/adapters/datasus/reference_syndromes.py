"""Match AESOP reference syndrome definitions against cluster assignments.

Codes are identified by ``(code, code_type)``: CIAP-2 and CID-10 share code shapes
(``A77`` is dengue in CIAP-2 and spotted fever in CID-10), so a bare code is ambiguous.
Following the AESOP convention, CID-10 reference codes match at the three-character
category level, while CIAP-2 and AB codes match exactly.
"""

import polars as pl

KEY_COLUMNS = ["code", "code_type"]

type CodeKey = tuple[str, str]


def with_match_key(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        pl.when(pl.col("code_type") == "cid10")
        .then(pl.col("code").str.slice(0, 3))
        .otherwise(pl.col("code"))
        .alias("match_key")
    )


def match_reference_codes(anchor: pl.DataFrame, assignments: pl.DataFrame) -> pl.DataFrame:
    """Rows of ``assignments`` whose code falls under a reference code of ``anchor``."""
    anchor_keys = with_match_key(anchor).select("match_key", "code_type").unique()
    return with_match_key(assignments).join(
        anchor_keys, on=["match_key", "code_type"], how="inner"
    )


def _keys(frame: pl.DataFrame) -> set[CodeKey]:
    return set(frame.select(KEY_COLUMNS).iter_rows())


def presence_matrix(
    anchor: pl.DataFrame,
    assignments_by_city: dict[str, pl.DataFrame],
    *,
    threshold_fraction: float,
) -> pl.DataFrame:
    """Wide table of codes against the coherent clusters of each city.

    Rows are the reference codes in their published order, then the codes matched
    through a reference category, then every other code present in a displayed
    cluster. ``REFERENCE`` marks the reference codes. One column per cluster whose
    precision (share of its codes matching the reference) reaches
    ``threshold_fraction``, named ``<city> / cluster <id>``, dominant cluster first.
    """
    anchor_keys: list[CodeKey] = list(dict.fromkeys(anchor.select(KEY_COLUMNS).iter_rows()))
    matched_keys: set[CodeKey] = set()
    other_keys: set[CodeKey] = set()
    columns: list[tuple[str, set[CodeKey]]] = []

    for city, assignments in assignments_by_city.items():
        hits = match_reference_codes(anchor, assignments)
        if hits.is_empty():
            continue
        city_matched = _keys(hits)
        matched_keys |= city_matched
        coherent = (
            hits.group_by("cluster_id")
            .agg(pl.len().alias("reference_codes"))
            .join(assignments.group_by("cluster_id").agg(pl.len().alias("size")), on="cluster_id")
            .filter(pl.col("reference_codes") / pl.col("size") >= threshold_fraction)
            .sort(["reference_codes", "cluster_id"], descending=[True, False])
        )
        for cluster_id in coherent["cluster_id"]:
            present = _keys(assignments.filter(pl.col("cluster_id") == cluster_id))
            other_keys |= present - city_matched
            columns.append((f"{city} / cluster {cluster_id}", present))

    reference_keys = set(anchor_keys) | matched_keys
    row_keys = [
        *anchor_keys,
        *sorted(matched_keys - set(anchor_keys)),
        *sorted(other_keys - reference_keys),
    ]
    return pl.DataFrame(
        [
            {
                "code": code,
                "code_type": code_type,
                "REFERENCE": "X" if (code, code_type) in reference_keys else "",
                **{name: "X" if (code, code_type) in present else "" for name, present in columns},
            }
            for code, code_type in row_keys
        ],
        schema={"code": pl.String, "code_type": pl.String, "REFERENCE": pl.String}
        | {name: pl.String for name, _ in columns},
    )
