# Working 2nd-order cascade YawSMC (FOLLOW)

Path-1 FOLLOW eval with cascaded SMC:

- \(e_y, e_\psi \rightarrow r_d \rightarrow\) yaw-rate sliding surface
- Gains: \(\lambda_\psi=0.3\), \(\lambda_y=0.015\), \(k=0.20\), \(\phi=0.30\), \(\alpha_{ff}=1\)

| wind | progress | CTE_rms |
|------|----------|---------|
| -135 | 52.2%    | 11.7 m  |
| -45  | 99.4%    | 5.9 m   |
| 0    | 100%     | 5.5 m   |
| +45  | 100%     | 5.6 m   |

Reach/run CTE ≈ 6 m (was ~18–24 m with heading-only SMC).
