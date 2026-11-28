# Bundled input data

These CSVs ship with the installed package. Start with the
[data chapter](../../docs/data-and-graphs.md) or [API reference](../../docs/api/graphs.md).

| File | Schema | Role |
| --- | --- | --- |
| `mortality_cases.csv` | Date plus 2,478 municipalities; 1,201 weeks | Observed counts and mortality history |
| `2m_mean_dewpoint_temperature.csv` | Weekly municipality table | First graph feature; excluded from training weather context |
| `2m_mean_temperature.csv` | Weekly municipality table | Second graph feature; training temperature |
| `2m_relative_humidity.csv` | Weekly municipality table | Third graph feature; training humidity |
| `total_precipitation.csv` | Weekly municipality table | Fourth graph feature; training precipitation |
| `10m_wind_speed.csv` | Weekly municipality table | Fifth graph feature; training wind |
| `edges.csv` | One municipality per row | Identifiers, states, coordinates, population, creation weeks |
| `adjacency_matrix.csv` | CVEGEO index and 2,478 columns | Adjacency distances |
| `Epidemiological_Weeks.csv` | Year, Week_Number, FECHA_DEFUNCION | Supplied calendar-to-epidemiological-week mapping |

Despite its name, `edges.csv` is a metadata table. Its columns are `CVEGEO`,
`CVE_ENT`, `CVE_MUN`, `NOMGEO` (state), `NOMMUN` (municipality), `centroid_lon`,
`centroid_lat`, `creation_week`, and `Population`. Connectivity comes from the
adjacency matrix: positive off-diagonal entries supply edges; blanks and zeros do
not. The latest graph has 2,478 nodes and 7,203 undirected edges.

Weekly tables cover `2003/01`–`2025/53`. Use supplied labels rather than an ISO
calendar assumption. Identifiers are five-character CVEGEO strings. Matching
municipality sets are reordered explicitly; duplicate, missing, or unexpected
identifiers raise errors. Index headers may be Date or Epidemiological_Week.
Los Cabos and Loreto use `03004` and `03005`; the dewpoint header corrections
preserve numeric values.

Weekly graphs filter by creation week. Training keeps fixed municipality order
and topology. H training channels are temperature, precipitation, humidity, and
wind in that order; MOH excludes weather features but still requires the files.
See [preprocessing](../../docs/training.md) for transformations and missing-value
handling.

These are supplied preprocessed inputs; the repository does not rebuild upstream
data collection. The [reproduction notebook](../../notebooks/reproduce_results.ipynb)
checks all archived observation tables against municipal mortality and its spatial
sums. Keep input files unchanged for comparison with the saved forecasts.

[Guide](../../docs/README.md) · [Forecast archive](../../forecasts/README.md)
