"""
Robust Scaling

    x_scaled = (x - median) / IQR

    IQR = Q3 - Q1     (Q1 = 25th percentile, Q3 = 75th percentile)

- uses median and IQR instead of mean and std, so outliers barely affect it
- median becomes 0; the middle 50% of values fall roughly between -0.5 and 0.5
- median and IQR must come from TRAIN data only

Example: [10, 20, 30, 40, 1000]
    median = 30, Q1 = 20, Q3 = 40, IQR = 20
    10 -> (10 - 30) / 20 = -1.0
    30 -> (30 - 30) / 20 =  0.0
    40 -> (40 - 30) / 20 =  0.5
    1000 (outlier) -> (1000 - 30) / 20 = 48.5   (other values stay small)
"""
