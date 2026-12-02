"""The two retrieval channels — dense (meaning) and BM25 (exact tokens).

Both return `list[(chunk_id: str, score: float)]` ranked best-first, over the SAME pre-filtered
candidate universe, so RRF fuses like with like. Kept deliberately diverse: the dense channel
searches the embedded retrieval text (a table's LLM summary, a chart's caption, prose), while BM25
also indexes each chunk's RAW content — so exact tokens buried in a serialized table ($175, NVDA.O,
FY26) that never entered the vector space are still findable. See doc/decisions.md.
"""
