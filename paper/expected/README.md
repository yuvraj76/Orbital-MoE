# Numerical targets

For the six conditions and five service costs in the revised manuscript, see [Six-condition Table III](../README.md#six-condition-table-iii). The targets below retain the original v1.0.0 checks.

Run both reproduction commands in the [paper guide](../README.md) first. Then run this check from the repository root, using those commands' output directories.

~~~bash
python -B paper/check_claims.py --paper ../orbital-moe-results/paper-data --study ../orbital-moe-results/study-data
~~~

Use the plot output directory in place of the tables-only directory to check the generated PDF and PNG file hashes against the same invocation's provenance. File hashes detect changes after generation. Compare the plotted **data** across machines, since different rendering libraries can produce different graphics files. The check exits with code 2 on a mismatch and identifies the field or file.

The generators do not read these targets. They calculate results from retained data. The check compares the regenerated outputs with the following fixed values.

| File | Source and acceptance rule |
| --- | --- |
| [table_iii.csv](table_iii.csv) | The 84 numbers in the original five-condition LaTeX export. Each of the six policies contributes five completion means, five 95% interval half-widths and four hotspot costs. Both the CSV rounded to the printed precision and the numerical LaTeX cells must match. |
| [figure_2.csv](figure_2.csv) | The original ten-seed gain summary for the five demand shares. The gain is the policy completion percentage minus Local-only in the same seed. The baseline has zero gain and zero interval width. |
| [figure_3.csv](figure_3.csv) | An independent calculation from integer completed and offered counts by origin in the B90 core rows of [reference_service.csv](../../study/reference_results/reference_service.csv). Each seed percentage was calculated as a rational number before taking means and sample variances. |
| [study.csv](study.csv) | An independent calculation from the retained [seed metrics](../study_results/paper_10seeds/seed_metrics.csv) at 0.5 requests/min and six bandwidth factors from 0.25 to 2 times nominal. Each condition and policy uses ten seeds. Offered, completed and foreign-branch counts are sums across seeds. Completion is the equal-weight average of ten seed percentages. |

For both figures the pointwise 95% half-width is the 0.975 Student-t quantile with nine degrees of freedom times the sample standard deviation divided by the square root of ten. The numerical targets for the figures and study retain ten decimal places. Absolute tolerance is 0.00000001 percentage points for means, demand shares and interval endpoints or half-widths. This accommodates rounding of the targets and minor differences in the tabulated Student-t constant. Counts must agree exactly.

The check also covers the displayed hotspot gains, provider completion percentages, control traffic, assisting-provider energy comparison, Eager bandwidth comparison and low-load Random mean. At 0.5 requests/min Random completes 148 of 155 requests for seed 105 and every request for the other nine seeds. Its mean of seed percentages is 99.5483870968%, displayed as 99.5%.

The check concerns regenerated results from retained evidence. A separate fresh simulation is needed to test model execution on a new machine.
