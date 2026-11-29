# One historical EURUSD five-minute training example

At 2013-01-02T10:00:00.000+00:00 the completed Bid close was 1.32645. The earlier extreme A was 1.32867 in the bar ending 2013-01-02T09:15:00.000+00:00. The later extreme B was 1.32521 in the bar ending 2013-01-02T09:35:00.000+00:00. Both anchors were fixed by 2013-01-02T09:55:00.000+00:00. The signed retracement was 0.35838, with a one-bar change of +0.04913.

The first paired quote of the entry minute arrived at 2013-01-02T10:01:00.037+00:00, Bid 1.32610, Ask 1.32617. A hypothetical long bought the Ask and a short sold the Bid. The terminal quote arrived at 2013-01-02T10:31:00.026+00:00, Bid 1.32385, Ask 1.32393. The midpoint moved -16.929 bps. The entry training targets were -18.493 net bps long, +15.365 short and zero for flat.

On the same long at 2013-01-02T10:15:00.000+00:00, the position was 839.963 seconds old. The last known Bid was 1.32622, giving a liquidation mark of -0.623 net bps. Best and worst observed sided excursions were +2.338 and -4.675 gross bps. The exit-now order could sell at 1.32616 at 2013-01-02T10:16:00.158+00:00. That returned -1.075 net bps versus -18.493 at the common terminal mark. The hold-minus-exit training target was -17.418 bps. It matured by 2013-01-02T10:32:00.000+00:00.

This example generates historical training labels for all actions. The forward comparison uses earlier-fitted forecasts to choose an action. Both sided paths, last-bar OHLC and exact timestamps are in [the machine-readable tracer](TRACER.json).
