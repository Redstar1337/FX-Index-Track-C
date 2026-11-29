# Shared input map

The sibling first-wave DELIVERY.json is 586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098. Its safe Tape, NY17/XNYS sessions, known-at rulers, sided FX and modeled index pricing can be reused with the new endpoint explicitly identified.

**Existing project fields.** project_features.py exposes exact close-time joins to fxi-track-b-cross-timeframe-20261126/run/04_development_tapes. It binds metadata, timestamps, field names, axis order and feature tensor. Only the decision-minute column of the book is read. Pass integer UTC minutes and side +1 long or −1 short. Five common momentum fields are MACD, MACD change, RADS level, RADS gap and distance from EMA174. The 5m/15m tapes further contain signal, slope and curvature, RADS cross, and EMA89/174/729 features. Definitions and units are in each FIELDS.json. The 37 common raw fields also include body, spread, true range, favorable and adverse edges, prior-session position and market clock.

**Track B comparison.** The earlier Track B cross-clock study compared setup-free target-clock and pooled entries and learned held exits across 1m/3m/5m/15m/30m. Its common target was the next eligible opening to session liquidation under each market's costs. Track C adds clean path, side-conditional uncertainty, structural failure, deadline risk, and named-math or interaction comparisons. Track B's Nasdaq CFD/native agreement study is a separate clock-specific gate. An in-progress Track B outcome is outside this readback.

**Dated events.** fxi-owner-replay-and-fed-calendar-20261128/track-b has the dated FOMC calendar with 39 earlier and 31 forward regular 14:00 events, exceptions and ordinary matches. It supports an event-time range question. The payroll archive has sparse same-time survey and release witnesses.

**Regional daily data.** The preceding wave binds the US three-name histories and permanent identity witnesses and the GCC 2007–2021 sanitized projection. The latter certifies one 2012 transition for 15 members and zero next-session pairs in our modelling window. Use each market's eligible calendar and preserve gaps.
