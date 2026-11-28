# Generated EDA findings

- Dataset size: **900** synthetic resume/job pairs.
- Positive label share: **28.0%**; negative share: **72.0%**.
- Mean skill overlap: **0.622**; median: **0.600**.
- Duplicate resume/job pair count: **0**.
- Missing values in required text/label columns: **0**.
- Mean label rate among overlap >= 0.65: **56.8%**.
- Mean label rate among overlap < 0.65: **0.0%**.
- Label rate by role and experience requirement is shown in the tables below.

## Label rate by role
| role                    |   examples |   positive_rate |   mean_overlap |
|:------------------------|-----------:|----------------:|---------------:|
| business analyst        |        185 |           0.286 |          0.629 |
| cloud intern            |        166 |           0.271 |          0.626 |
| data analyst            |        168 |           0.25  |          0.598 |
| machine learning intern |        206 |           0.277 |          0.621 |
| software developer      |        175 |           0.314 |          0.634 |

## Label rate by required experience
|   required_experience |   positive_rate |
|----------------------:|----------------:|
|                     0 |           0.468 |
|                     1 |           0.268 |
|                     2 |           0.242 |
|                     3 |           0.259 |
|                     4 |           0.141 |

## Visualizations
- `eda_class_balance.png`: synthetic label counts.
- `eda_overlap_vs_label.png`: label rate by overlap band.
- `eda_role_label_rate.png`: label rate by role.

These are computed from synthetic data and rule-generated labels. Do not interpret them as real hiring findings.