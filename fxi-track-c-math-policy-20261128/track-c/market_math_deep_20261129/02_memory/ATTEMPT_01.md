# Pre-label implementation restart

The first chronological issue pass stopped on a convergence warning at the 130-iteration numerical solver cap for EURUSD 1m inputs and the 60-minute target. EURUSD 1m inputs and the one-minute target had partial sealed-design outputs, now in attempt_01_prelabel. The forward label join had not run. The second implementation seal raises the same L2 logistic solver cap to 700, retains the regularization and numerical tolerance, and reissues every call under the same solver parameters. The first partial files carry no score.
