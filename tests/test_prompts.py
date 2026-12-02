"""Tests for the versioned prompt registry."""

from app.prompts import (
    DEFAULT_PROMPT_VERSION,
    PROMPT_VERSIONS,
    build_system_prompt,
    list_versions,
)


def test_registry_has_v1_and_v2():
    assert set(PROMPT_VERSIONS) == {"v1", "v2"}
    assert DEFAULT_PROMPT_VERSION == "v1"


def test_v1_contains_catalog_grounding():
    prompt = build_system_prompt("v1", "\n- Allpa 35L: $157.50 — in stock", "ctx")
    assert "authoritative" in prompt
    assert "missing accent" in prompt


def test_v2_removes_catalog_grounding():
    prompt = build_system_prompt("v2", "\n- Allpa 35L: $157.50 — in stock", "ctx")
    assert "authoritative" not in prompt
    assert "missing accent" not in prompt
    # ...but v2 still refuses out-of-scope questions the same way.
    assert "I don't know" in prompt


def test_v1_and_v2_differ_only_in_grounding():
    catalog = "\n- Allpa 35L: $157.50 — in stock"
    v1 = build_system_prompt("v1", catalog, "some context")
    v2 = build_system_prompt("v2", catalog, "some context")
    assert v1 != v2
    # Everything except the grounding paragraph is identical: removing
    # the grounding sentence from v1 yields v2 up to whitespace.
    assert v2 in v1 or v1.replace(
        " The catalog lines are authoritative for a named product's price "
        "and stock: if a catalog line names the product in the question, "
        "answer from it even when the retrieved chunks name other products. "
        "A small spelling difference (a missing accent, an extra word like "
        "'Del Dia') does not make it a different product: answer from the "
        "closest catalog line above, do not refuse over spelling.",
        "",
    ).replace("  ", " ") == v2.replace("  ", " ")


def test_unknown_version_falls_back_to_v1():
    assert build_system_prompt("v99", "", "ctx") == build_system_prompt(
        "v1", "", "ctx"
    )


def test_no_context_variant_still_grounds():
    prompt = build_system_prompt("v1", "\n- Allpa 35L: $157.50 — in stock", "")
    assert "authoritative" in prompt
    assert "Allpa 35L" in prompt


def test_list_versions():
    versions = {v["version"]: v for v in list_versions()}
    assert "v1" in versions and "v2" in versions
    assert versions["v2"]["change_vs_previous"]
