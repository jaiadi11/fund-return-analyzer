# Financial Methodology & Mathematical Specifications

This document defines the exact mathematical formulations, conventions, and operational policies used throughout the Mutual Fund Return Analyzer. These specifications are invariant across calculation modules, UI presentations, tests, and persistence layers.

---

## 1. Input Conventions and Data Alignment
- **Frequency**: Monthly return series $r_t$, normalized internally to decimal fractions (e.g., $+2.5\% \rightarrow +0.025$).
- **Sample Length**: $n$ monthly observations over the verified observation period.
- **Short History Threshold**: Minimum $n \ge 12$ monthly observations (configurable, flagged with warning if $n < 12$).
- **Missing Data Policy**:
  - Missing or non-numeric values are explicitly flagged and never silently coerced to 0.0.
  - Pairwise alignment is enforced for correlation calculations (pairwise-complete overlap).
  - Listwise (all-available) intersection is enforced for portfolio analysis: only months where all constituent funds have valid return observations are included.
- **Degrees of Freedom**: Sample standard deviation and covariance use Bessel's correction with $\text{ddof} = 1$.

---

## 2. Fund Return & Risk Metrics

### 2.1 Geometric Annualised Return ($R_{\text{ann}}$)
Compounded annual growth rate (CAGR) computed from monthly total returns:
$$R_{\text{ann}} = \left( \prod_{t=1}^n (1 + r_t) \right)^{\frac{12}{n}} - 1$$
*Note: Defined only when $(1 + r_t) > 0$ for all $t$.*

### 2.2 Risk / Annualised Volatility ($\sigma_{\text{ann}}$)
Sample monthly volatility scaled to annual frequency:
$$\sigma_m = \sqrt{\frac{1}{n-1} \sum_{t=1}^n (r_t - \bar{r})^2} \quad (\text{ddof} = 1)$$
$$\sigma_{\text{ann}} = \sigma_m \times \sqrt{12}$$

### 2.3 Sharpe Ratio ($S$)
Measures excess return over the risk-free rate per unit of total risk:
Given user-specified annual effective risk-free rate $r_{f,a}$ (default 0.0%):
$$r_{f,m} = (1 + r_{f,a})^{\frac{1}{12}} - 1$$
$$S = \frac{12 \times \frac{1}{n} \sum_{t=1}^n (r_t - r_{f,m})}{\sqrt{12} \times \sigma_m} = \frac{\sqrt{12} \times \text{mean}(r_t - r_{f,m})}{\sigma_m}$$
*Edge cases: If $\sigma_m = 0$ (zero volatility), Sharpe is undefined; displayed as "N/A (zero volatility)".*

---

## 3. Advanced Downside Risk Metrics

### 3.1 Minimum Acceptable Return (MAR)
Monthly MAR derived from annual MAR (defaulting to annual risk-free rate $r_{f,a}$):
$$\text{MAR}_m = (1 + \text{MAR}_a)^{\frac{1}{12}} - 1$$

### 3.2 Downside Deviation ($\delta_{\text{down}}$)
Root-mean-squared underperformance relative to MAR taken across all $n$ observations:
$$\delta_m = \sqrt{\frac{1}{n} \sum_{t=1}^n \left( \min(r_t - \text{MAR}_m, 0) \right)^2}$$
$$\delta_{\text{ann}} = \delta_m \times \sqrt{12}$$

### 3.3 Sortino Ratio ($S_{\text{sortino}}$)
Excess return per unit of downside risk:
$$S_{\text{sortino}} = \frac{12 \times \frac{1}{n} \sum_{t=1}^n (r_t - \text{MAR}_m)}{\sqrt{12} \times \delta_m}$$
*Edge cases: If $\delta_m = 0$ (no losses below MAR), Sortino is undefined; displayed as "N/A (no downside deviation)".*

### 3.4 Maximum Drawdown ($\text{MDD}$) and Underwater Series
Cumulative wealth index $W_t$ initialized at $W_0 = 1.0$:
$$W_t = W_0 \times \prod_{s=1}^t (1 + r_s)$$
Trailing peak wealth:
$$P_t = \max_{0 \le s \le t} W_s$$
Drawdown at month $t$:
$$DD_t = \frac{W_t}{P_t} - 1 \quad (\le 0)$$
$$\text{MDD} = \min_{1 \le t \le n} DD_t$$
The exact dates corresponding to the peak ($P_t$) and subsequent trough ($W_t$) are identified and recorded.

---

## 4. Correlation Analysis
Pearson correlation coefficient computed on pairwise-aligned monthly returns:
$$\rho_{ij} = \frac{\sum_{t \in T_{ij}} (r_{i,t} - \bar{r}_i)(r_{j,t} - \bar{r}_j)}{\sqrt{\sum_{t \in T_{ij}} (r_{i,t} - \bar{r}_i)^2} \sqrt{\sum_{t \in T_{ij}} (r_{j,t} - \bar{r}_j)^2}}$$
- Diagonal elements equal $1.0$ for valid series.
- Overlap count $n_{ij} = |T_{ij}|$ is explicitly tracked and displayed.
- Constant return series have $\sigma = 0$ yielding undefined correlation, displayed as `N/A`.

---

## 5. Indexed Growth & Rolling Returns

### 5.1 Indexed Growth
Hypothetical compound trajectory starting from an initial capital $C_0$ (default ₹10,000):
$$V_t = C_0 \times \prod_{s=1}^t (1 + r_s)$$

### 5.2 Rolling Annualised Return
For a rolling window of $w$ consecutive months ($w \in \{3, 6, 12, 36, \dots\}$):
$$R_{\text{roll}, t}(w) = \left( \prod_{s=t-w+1}^t (1 + r_s) \right)^{\frac{12}{w}} - 1$$
If $w > n$, rolling returns are unavailable and a clear warning is surfaced. When $w = n$, the single rolling return exactly matches the overall geometric annualized return.

---

## 6. Portfolio Analytics
- **Rebalancing Convention**: Constant weights $w_i$, monthly rebalanced ($r_{p,t} = \sum_{i=1}^k w_i r_{i,t}$).
- **Weight Constraint**: $\sum_{i=1}^k w_i = 1.0$ ($100\%$).
- **Portfolio Volatility Formula & Cross-Check**:
  Let $\mathbf{w}$ be the weight vector and $\mathbf{\Sigma}$ be the monthly sample covariance matrix ($\text{ddof} = 1$).
  $$\sigma_{p,m} = \sqrt{\mathbf{w}^T \mathbf{\Sigma} \mathbf{w}}$$
  $$\sigma_{p,\text{ann}} = \sigma_{p,m} \times \sqrt{12}$$
  Empirical portfolio return series $r_{p,t}$ sample standard deviation matches $\sigma_{p,\text{ann}}$ within floating-point tolerance.
- **Risk Contribution of Fund $i$**:
  $$\text{Contribution}_i = \frac{w_i (\mathbf{\Sigma} \mathbf{w})_i}{\mathbf{w}^T \mathbf{\Sigma} \mathbf{w}}$$
  Sum of percentage risk contributions equals $1.0$ ($100\%$).

---

## 7. Metadata and Audit Trails
Every analysis run records:
- Risk-free rate ($r_{f,a}$) and MAR ($MAR_a$)
- Observation count ($n$) and Date Range
- Degrees of freedom ($\text{ddof} = 1$)
- Missing data policy (Pairwise complete for correlation, listwise complete for portfolio)
- Calculation engine version
