import pandas as pd
import math

df = pd.read_csv('c:/Users/yuhan/Main/github/AP_Research_Traffic/SimpleIntersectionWithTurnsAndBetterLogging/training_log.csv')
df = df[(df['episode'] >= 250) & (df['episode'] <= 500)]

avg_queue = df['avg_queue'].dropna()
avg_wait = df['avg_wait'].dropna()

def one_sample_t_test(data, pop_mean, alternative='less'):
    n = len(data)
    mean = data.mean()
    std = data.std() # ddof=1 by default in pandas
    
    t_stat = (mean - pop_mean) / (std / math.sqrt(n))
    
    # Normal approximation for p-value
    # CDF for normal distribution: 0.5 * erfc(-x / sqrt(2))
    p_val = 0.5 * math.erfc(-t_stat / math.sqrt(2))
    
    return mean, std, t_stat, p_val

print("Queue Length:")
mean_q, std_q, t_stat_q, p_val_q = one_sample_t_test(avg_queue, 0.695)
print(f"Mean: {mean_q:.4f}, SD: {std_q:.4f}")
print(f"t-statistic: {t_stat_q:.4f}, p-value (normal approx): {p_val_q:.4e}")

print("\nWait Time:")
mean_w, std_w, t_stat_w, p_val_w = one_sample_t_test(avg_wait, 2.607)
print(f"Mean: {mean_w:.4f}, SD: {std_w:.4f}")
print(f"t-statistic: {t_stat_w:.4f}, p-value (normal approx): {p_val_w:.4e}")
