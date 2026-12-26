# Paper scripts

Numerical experiments of the paper

  Bos, M. S. (2026), "Faster analysis of GNSS time series", Journal of
  Geodesy, in press, https://doi.org/10.1007/s00190-026-02138-6

| Directory        | Paper figures | Contents |
|------------------|---------------|----------|
| stability_test/  | Fig. 6 | GSA / Durbin-Levinson vs Cholesky on ill-conditioned Toeplitz matrices |
| gap_sweep/       | Fig. 5 | fast path vs FullCov at 0-40 % gaps, uniform + clustered patterns |
| single_core/     | Section 5 text | threads, memory and parallel runs of single-core Hector v3.2 |
| vs_cpp_gmwmx2/   | Figs. 3-4, Table 4 | timing vs Hector C++ v2.2 and vs the gmwmx2 R package; evaluation counts with both stopping rules |

Each directory contains the scripts AND the raw results measured for the
paper (Apple M4, macOS), so every figure and Table 4 can be re-created
immediately (hector-ts 3.2 or later; the scripts may be started from any
directory):

    python3 run_all.py --check   # which optional external tools are present
    python3 run_all.py           # quick: smoke tests + all figures (~5 min)
    python3 run_all.py --full    # regenerate raw results (hours; see --help)

Timing values are machine-dependent; the paper's conclusions rest on the
scaling with series length and gap fraction, which any machine reproduces.

## Optional external tools (only for the vs_cpp_gmwmx2 comparisons)

Everything except the two timing *comparisons* is pure Python and needs
only the hector-ts package.  The comparisons of the paper's Figs. 3-4
and Table 4 additionally require:

  - **Hector C++ v2.2** (https://teromovigo.com/hector/): the
    `estimatetrend` binary of that version must be reachable on your
    PATH under the name `estimatetrend_2.2` (or at
    `/usr/local/bin/estimatetrend_2.2`), so that it does not collide
    with the Python `estimatetrend`.
  - **R with the gmwmx2 package**: `Rscript` on the PATH and
    `install.packages("gmwmx2")` (CRAN; see
    https://github.com/SMAC-Group/gmwmx2).  The scripts call it
    non-interactively through `gmwmx2_runner.R`.

`run_all.py --check` reports which of these are found.  If a tool is
installed under a different name or location, run `python3
setup_tools.py`: it searches, validates (rejecting the Hector v3
`estimatetrend` if pointed at it by mistake), asks for paths where
needed, and stores the result in `tools.json`, which all scripts consult
first.  When a tool is missing, `run_all.py --full` prints a SKIPPED
notice for both comparison runs (they share their synthetic series, so
they run as a pair) and continues with everything else; the comparison
figures are then re-drawn from the shipped results instead.  Nothing
crashes in their absence.

`gap_sweep/station_gap_blocks.json`
holds the observed gap-block lengths of eight European IGS stations
(extracted from Nevada Geodetic Laboratory tenv files) used to generate
realistic clustered gap patterns.

These scripts are also archived with a persistent identifier (DOI, see the
paper's Code availability section) in the exact version used for the paper.
