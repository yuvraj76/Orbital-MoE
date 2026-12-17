# Independent timing checks

The self-contained timing reference module derives represented prefill and decode boundaries from full transaction records. The timing-observer tests compare those independently reconstructed boundaries with the compact timing output, including failed request prefixes and successive decode intervals.

The parser checks layer order, both expert branch finishes, joins, request identities, and terminal outcomes. This supplies a second calculation of recorded event timing; it does not establish hardware inference latency.
