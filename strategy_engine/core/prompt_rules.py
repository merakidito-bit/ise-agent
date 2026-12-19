"""Shared prompt clauses used across generative nodes.

Kept in one place so the same instruction reaches every node that
needs it and the wording never drifts between them.
"""

from __future__ import annotations

# Geographic-breadth rule. Analytical runs tend to fixate on one or
# two convenient countries when a decision names a broad region; this
# names the member markets explicitly and requires broad coverage, so
# insights and research are not skewed to a handful of examples.
REGION_RULE = (
    "When the decision references a broad region, investigate its "
    "full set of member markets, not one or two convenient "
    "examples. Name and reason across the relevant countries:\n"
    "- ASEAN / Southeast Asia (11 markets): Brunei, Cambodia, "
    "Indonesia, Laos, Malaysia, Myanmar, the Philippines, "
    "Singapore, Thailand, Vietnam, and Timor-Leste.\n"
    "- South Asia: India, Pakistan, Bangladesh, Sri Lanka, Nepal, "
    "Bhutan, the Maldives, and Afghanistan.\n"
    "- the EU (27 member states): among them Germany, France, "
    "Italy, Spain, the Netherlands, Poland, Belgium, Sweden, "
    "Austria, Ireland, and Denmark, alongside the other members.\n"
    "Cover the region broadly and note material differences across "
    "markets; do not narrow to a few countries unless the evidence "
    "specifically singles them out."
)

# Tentativeness rule. While evidence is placeholder or inconclusive,
# specific market / channel / sequence judgements must read as
# working priorities to test, not settled conclusions. Keeps the
# analysis honest about how much is actually established.
TENTATIVENESS_RULE = (
    "While the evidence is placeholder or inconclusive, do not "
    "state a specific market, channel, partner, or sequence as an "
    "established conclusion (do not write 'Singapore is viable' or "
    "'the distributor model is weak'). Frame such judgements as a "
    "working priority or a hypothesis to test -- for example, "
    "'Singapore may be the first market to validate because it "
    "appears structurally simpler'. Market ranking and channel "
    "choice are things to test in the next action, not settled "
    "findings. Keep the insight sharp; keep the commitment tentative."
)

# No-ids rule. Internal lineage ids are for the structured fields,
# never for reader-facing prose, where they read as noise.
NO_IDS_RULE = (
    "In every prose field, name concepts in plain words; never "
    "write an internal id (H-, INS-, EV-, WL-, S-) into prose."
)
