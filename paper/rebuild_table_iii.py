"""Rebuild the six-condition Table III from Orbital MoE v1.0.0 outputs. Standard library only."""
import argparse
import csv
import math
import io
import hashlib
from pathlib import Path

# SHA-256 of the six-condition reference CSV at the manuscript precision.
# UTF-8, Excel CSV dialect, CRLF line endings, no byte-order mark.
EXPECTED = 'e6db453dd29521e715160f0972c2d7f93e5a8bb4b4102440206ad508cc06a026'

ARMS = ['random','local','lf','eager','mpo_route_demand_4q','mpo_no_protection_wait']
CONDITIONS = [('Balanced, 0.5 req/min','balanced_05'),('Balanced, 2 req/min','balanced_2'),
              ('Balanced, 6 req/min','balanced_6'),('Hotspot, 90% at P0','hotspot_90'),
              ('Low energy at P0','low_energy'),('Low ISL bandwidth','low_bandwidth')]
COSTS = [('Mean latency (s)','mean_latency_s',1),('95th-percentile latency (s)','p95_latency_s',1),
         ('Dynamic energy (Wh/comp.)','dynamic_energy_Wh_per_completion',2),
         ('Expert data (MiB/comp.)','boundary_data_MiB_per_completion',1),
         ('Est. control data (MiB/comp.)','estimated_control_MiB_per_completion',1)]

def read_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def by_arm(rows):
    result={r['arm']:r for r in rows}
    if len(rows)!=6 or set(result)!=set(ARMS):
        raise ValueError('Expected one entry for each of the six policies')
    return [result[a] for a in ARMS]

def build(root):
    rows=by_arm(read_rows(root/'paper/table_iii.csv'))
    low=by_arm([r for r in read_rows(root/'study/ten_seed_summary.csv')
                if r['phase']=='core' and r['case']=='A0.5' and r['metric']=='completion_pct'
                and float(r['delay_s'])==0 and int(r['n'])==10])
    for r,l in zip(rows,low):
        r['balanced_05_completion_pct']=l['mean']
        lo, mean, hi = map(float, (l['ci95_lower'], l['mean'], l['ci95_upper']))
        if not (lo <= mean <= hi and math.isclose(hi - mean, mean - lo, abs_tol=1e-8)):
            raise ValueError('Invalid low-load confidence interval')
        r['balanced_05_ci95_half_pp'] = (hi - lo) / 2
    table=[['Metric']+[r['policy'] for r in rows]]
    lines=[]
    for i,(label,key) in enumerate(CONDITIONS+[(x[0],x[1]) for x in COSTS]):
        rate=i<len(CONDITIONS)
        dp=1 if rate else COSTS[i-len(CONDITIONS)][2]
        vals=[float(r[key+'_completion_pct' if rate else key]) for r in rows]
        errors=[float(r[key+'_ci95_half_pp']) for r in rows] if rate else [0]*6
        if not all(math.isfinite(x) and x>=0 for x in vals+errors):
            raise ValueError(label)
        best,worst=(max(vals),min(vals)) if rate else (min(vals),max(vals))
        parts=[]; plain=[]
        for value,error in zip(vals,errors):
            number=f'{value:.{dp}f}'
            plain.append(number+(f' ± {error:.1f}' if rate else ''))
            if value==best:
                number=(r'\mathbf{' if rate else r'\textbf{')+number+'}'
            elif value==worst:
                number=r'\underline{'+number+'}'
            parts.append('$'+number+rf' \pm {error:.1f}$' if rate else number)
        table.append([label]+plain)
        lines.append(label.replace('%',r'\%')+'\n& '+'\n& '.join(parts)+r' \\')
    template=LAYOUT
    for n,line in enumerate(lines):
        template=template.replace('@@ROW'+str(n)+'@@',line)
    return table,template

LAYOUT = r'''\begin{table*}[!t]
\caption{Request completion under six operating conditions and service costs under the 90\% P0 hotspot (ten matched seeds).}
\label{t:metrics}
\centering
\begingroup
\small
\setlength{\tabcolsep}{3.0pt}
\renewcommand{\arraystretch}{1.20}

\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccc@{}}
\toprule
\textbf{Metric}
& \textbf{Random}
& \textbf{Local-only}
& \textbf{Local-first}
& \textbf{Eager}
& \shortstack{\textbf{Protected}\\\textbf{MPO}}
& \shortstack{\textbf{MPO-}\\\textbf{NoProtection}} \\
\midrule

\multicolumn{7}{c}{\textit{Request completion (\%): higher is better}} \\
\midrule[0.3pt]

@@ROW0@@

@@ROW1@@

@@ROW2@@

@@ROW3@@

@@ROW4@@

@@ROW5@@

\midrule
\multicolumn{7}{c}{\textit{Service costs under the 90\% P0 hotspot: lower is better}} \\
\midrule[0.3pt]

@@ROW6@@

@@ROW7@@

@@ROW8@@

@@ROW9@@

@@ROW10@@

\bottomrule
\end{tabular*}

\par\smallskip
\begin{minipage}{\textwidth}
\footnotesize
\textit{Note:} Entries show means and pointwise 95\% confidence half-widths over ten matched seeds. Latencies are calculated for completed requests in each seed. Energy and data include failed work and use pooled totals per completion. Estimated control traffic assumes 128 bytes per message. Best and worst values are marked in bold and underlined using the unrounded estimates.
\end{minipage}
\endgroup
\end{table*}
'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path,help='Output directory from reproduce_paper.py')
    p.add_argument('destination',type=Path,help='A new directory for the reconstructed table')
    args=p.parse_args()
    table,tex=build(args.results)
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\r\n").writerows(table)
    data = output.getvalue().encode("utf-8")
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Six-condition table differs from the reference at displayed precision")
    if args.destination.resolve().is_relative_to(args.results.resolve()):
        raise ValueError("Use a new destination outside the results directory.")
    args.destination.mkdir(parents=True, exist_ok=False)
    (args.destination / "table_iii_6_conditions.csv").write_bytes(data)
    (args.destination / "table_iii_6_conditions.tex").write_text(tex, encoding="utf-8")
    print("PASS: 36 means, 36 confidence half-widths and 30 service costs")


if __name__ == "__main__":
    main()
