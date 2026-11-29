# Midpoint tie correction

The original annual predictions, labels and scorecard remain sealed in the parent directory. A direct comparison against integer EURUSD quote ticks found three exact midpoint ties that floating arithmetic assigned a nonzero direction across the 2013–21 schedule. The signs were negative once in 2014, positive once in 2018 and negative once in 2021.

The registered definition grades an exact tie as non-up. Convert each displayed Bid and Ask to its integer count of 0.00001 USD ticks. Require accurate round-trip conversion. The change in their sums gives the exact sign and the signed midpoint-return numerator. Continue to price both sides' net targets through the same framework function. The frozen arms, training windows, economic rule, costs, reference exit, seed and study endpoint carry over. This implementation correction followed inspection of the initial development results.

The two scripts here reproduce the complete corrected run under this directory. The frozen study protocol and the original pickup are one directory above. Use the coordinator handback and corrected scorecard for the result.
