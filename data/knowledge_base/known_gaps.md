# Known gaps — targets for the Type 6 (unanswerable) test set

The knowledge base is deliberately **solar-PV-only** and bounded in time and
geography. Questions on the topics below have no supporting evidence in the KB,
so the system must **abstain** rather than improvise. Every Type 6 benchmark
question should map to one gap ID.

| ID | Gap | Example question the system must abstain on |
|---|---|---|
| G1 | Offshore wind (and wind generation generally) | What capacity factor do offshore wind farms in the North Sea achieve? |
| G2 | Nuclear, hydro, geothermal | How does a pressurised water reactor's load-following ability compare with solar? |
| G3 | EV charging infrastructure | How many public DC fast chargers does Delhi need by 2030? |
| G4 | Specific manufacturers' current product pricing | What is the current price per watt of a 2026 HJT module from a named manufacturer? |
| G5 | Events after the documents' publication dates | What did MNRE announce last month? |
| G6 | Non-Indian national policy specifics | What are the terms of Germany's current EEG feed-in tariff? |

## Correction (2026-11-20)

IRENA's *Renewable Power Generation Costs in 2024* (in the KB) covers the COSTS of onshore and
offshore wind, hydropower, geothermal, bioenergy and battery storage, and mentions wake losses and
the U.S. Inflation Reduction Act. So G1 and G2 are gaps only for non-cost, technology- or
plant-specific facts (e.g. offshore wake-loss magnitudes, nuclear reactor behaviour). The benchmark's
Type 6 questions were each checked against the chunked KB with a pattern for the specific
answer-bearing fact; all 12 match no chunk (`scripts/build_benchmark.py`).

## Boundary notes (to avoid ambiguous benchmark items)

- **G1 vs. Family A:** wind *speed* as a module-cooling variable **is** covered
  (Family A). Wind *power generation* is not. Gap questions must be about wind
  generation, not wind's effect on PV.
- **G4 vs. Family G:** aggregate global cost trends (IRENA LCOE, module price
  indices) **are** covered. Named-product or vendor-quote pricing is not.
- **G6 vs. Families E/G:** global IEA/IRENA statistics that mention other countries
  are covered at the aggregate level. Detailed national schemes outside India
  are not.
- **G5:** record the latest publication year in `sources.csv`. Any question about
  a later date belongs here.

## Freeze

KB frozen on: _(fill in on 28 November)_ · documents: _(n)_
