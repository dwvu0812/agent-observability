"""Prompt registry — every prompt the agent uses, versioned.

Each version is a function of (catalog_block, context) -> system prompt
string, so the eval can run the *same* questions against different
prompt versions and the drift script can measure what changed. Every
trace and every eval run records its ``prompt_version``.

- v1: the production prompt from shopify-support-agent (02/12/2026):
  catalog lines are authoritative for a named product's price/stock,
  spelling near-misses (missing accent, extra word) do not make it a
  different product, refuse with the exact "I don't know" sentence
  when the documents do not cover the question.
- v2: deliberate ablation — the catalog-grounding paragraph is REMOVED.
  The model must answer product questions from retrieved chunks only.
  Hypothesis (to be measured, not assumed): product-price questions
  whose chunk ranking is ambiguous (Del Día variants, "How much is the
  Allpa?") get worse or refuse more. The eval measures it; see README.
"""

from __future__ import annotations

REFUSAL_SENTENCE = "I don't know — the shop documents don't cover that."

# The one paragraph v2 deletes. Kept as a single constant so the diff
# between v1 and v2 is exactly one paragraph, nothing else.
_CATALOG_GROUNDING = (
    "The catalog lines are authoritative for a named product's price "
    "and stock: if a catalog line names the product in the question, "
    "answer from it even when the retrieved chunks name other products. "
    "A small spelling difference (a missing accent, an extra word like "
    "'Del Dia') does not make it a different product: answer from the "
    "closest catalog line above, do not refuse over spelling."
)


def _base(catalog_block: str, context: str, catalog_grounding: bool) -> str:
    grounding = f" {_CATALOG_GROUNDING}" if catalog_grounding else ""
    return (
        "You are the support assistant for Cotopaxi, an online "
        "outdoor gear shop. Answer briefly, in English, using ONLY the "
        f"shop documents and the catalog lines below.{grounding} "
        "If neither the documents nor the catalog lines cover the "
        f"question, reply exactly: \"{REFUSAL_SENTENCE}\" Returns start at "
        "https://returns.cotopaxi.com and warranty claims go to "
        "llamas@cotopaxi.com — never guess a price, a delivery date, "
        "or a stock quantity. When the documents state a product is in "
        "stock or out of stock, say so.\n"
        f"{catalog_block}\n\n"
        f"{context}"
    )


def _no_context(catalog_block: str, catalog_grounding: bool) -> str:
    grounding = f" {_CATALOG_GROUNDING}" if catalog_grounding else ""
    return (
        "You are the support assistant for Cotopaxi. "
        "Answer briefly, in English, using ONLY the catalog lines "
        f"below when they name the product in the question.{grounding} If you do "
        "not know the answer, reply exactly: "
        f"\"{REFUSAL_SENTENCE}\" Do not invent prices, delivery "
        "dates, or stock quantities."
        f"{catalog_block}"
    )


def build_system_prompt(
    prompt_version: str, catalog_block: str, context: str
) -> str:
    """Build the system prompt for a version. Unknown versions fall
    back to v1 (and the caller records the requested version, so a
    typo shows up in traces instead of silently changing behaviour)."""
    if prompt_version == "v2":
        if context:
            return _base(catalog_block, context, catalog_grounding=False)
        return _no_context(catalog_block, catalog_grounding=False)
    if context:
        return _base(catalog_block, context, catalog_grounding=True)
    return _no_context(catalog_block, catalog_grounding=True)


PROMPT_VERSIONS: dict[str, dict[str, str]] = {
    "v1": {
        "description": "Production prompt (shopify-support-agent 02/12): catalog lines authoritative for named products, accent-tolerant.",
        "change_vs_previous": "baseline",
    },
    "v2": {
        "description": "Ablation: catalog-grounding paragraph removed — product questions answered from retrieved chunks only.",
        "change_vs_previous": "removed catalog-grounding paragraph (see _CATALOG_GROUNDING)",
    },
}

DEFAULT_PROMPT_VERSION = "v1"


def list_versions() -> list[dict[str, str]]:
    return [
        {"version": v, **info} for v, info in PROMPT_VERSIONS.items()
    ]
