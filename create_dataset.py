"""
CREATE DATASET — OSFSS-W Credit Card Fraud Telemetry
=====================================================
Generates 'credit_card_fraud_streaming.csv':
  - 500 transaction rows (80% Normal, 20% Fraud)
  - 24 features arranged as 3 sequential streams of 8 features each
  - 1 label column 'is_fraud'

Run this ONCE before running the main pipeline:
    python create_dataset.py

Then run the main pipeline:
    python simple_osfss_demo_2.py
"""

import os
import numpy as np
import pandas as pd

CSV_FILENAME = 'credit_card_fraud_streaming.csv'


def create_dataset(n_samples=500, random_state=42):
    """
    Creates a realistic banking fraud telemetry dataset (500 transactions):
    - 20% Fraud (1), 80% Normal (0)
    - 24 features arriving in 3 sequential streams of 8 features each.
    - Features contain realistic overlap (AUC ~0.83-0.94, no 1.000).
    """
    np.random.seed(random_state)
    y = np.random.binomial(n=1, p=0.20, size=n_samples)

    # -------------------------------------------------------------
    # STREAM 1: Core Transaction Telemetry (8 Features)
    # -------------------------------------------------------------
    # Informative
    tx_amt   = np.where(y == 1, np.random.normal(108, 48, n_samples), np.random.normal(68, 36, n_samples))
    tx_vel   = np.where(y == 1, np.random.poisson(2.5, n_samples),    np.random.poisson(1.25, n_samples))
    pin_fail = np.where(y == 1, np.random.poisson(0.80, n_samples),   np.random.poisson(0.22, n_samples))
    # Redundant / Duplicate
    amt_eur  = tx_amt * 0.92 + np.random.normal(0, 3.0, n_samples)
    # Categorical / Weak signals
    card_type = np.random.choice([0, 1, 2], size=n_samples)
    theme     = np.random.randint(1, 6, size=n_samples)
    atm_hash  = np.random.normal(100, 15, size=n_samples)
    receipt   = np.random.binomial(1, 0.5, size=n_samples)

    # -------------------------------------------------------------
    # STREAM 2: Device & Browser Biometrics (8 Features)
    # -------------------------------------------------------------
    # Informative
    jitter   = np.where(y == 1, np.random.normal(89, 24, n_samples), np.random.normal(76, 21, n_samples))
    dev_risk = np.where(y == 1, np.random.beta(3.0, 2.7, n_samples), np.random.beta(2.2, 3.8, n_samples))
    known_dev = np.where(y == 1, np.random.binomial(1, 0.46, n_samples), np.random.binomial(1, 0.76, n_samples))
    # Redundant / Duplicates of earlier signals
    mob_amt_copy = tx_amt * 1.01 + np.random.normal(0, 2.0, n_samples)
    vel_copy     = tx_vel * 0.99 + np.random.normal(0, 0.20, n_samples)
    # Irrelevant Noise
    screen_dpi = np.random.choice([1.0, 1.25, 1.5, 2.0], size=n_samples)
    battery    = np.random.uniform(10, 100, size=n_samples)
    bluetooth  = np.random.poisson(2, size=n_samples)

    # -------------------------------------------------------------
    # STREAM 3: Geolocation & Network Telemetry (8 Features)
    # -------------------------------------------------------------
    # Informative
    dist_km = np.where(y == 1, np.random.exponential(80, n_samples), np.random.exponential(42, n_samples))
    is_vpn  = np.where(y == 1, np.random.binomial(1, 0.40, n_samples), np.random.binomial(1, 0.17, n_samples))
    acc_age = np.where(y == 1, np.random.exponential(190, n_samples), np.random.exponential(340, n_samples))
    # Redundant / Duplicates
    foreign_amt_copy = tx_amt  * 0.99 + np.random.normal(0, 2.5, n_samples)
    dist_copy        = dist_km * 1.0  + np.random.normal(0, 6.0, n_samples)
    # Irrelevant Noise
    wifi_freq   = np.random.choice([2.4, 5.0], size=n_samples)
    mtu_size    = np.random.choice([1420, 1500], size=n_samples)
    avatar_bytes = np.random.normal(2048, 200, size=n_samples)

    df = pd.DataFrame({
        # Stream 1
        'tx_amount':            tx_amt,
        'tx_velocity_1hr':      tx_vel,
        'failed_pin_count':     pin_fail,
        'tx_amount_eur_copy':   amt_eur,
        'card_type_code':       card_type,
        'customer_theme_id':    theme,
        'atm_device_hash':      atm_hash,
        'receipt_print_pref':   receipt,
        # Stream 2
        'keystroke_jitter_ms':      jitter,
        'device_risk_score':        dev_risk,
        'is_known_device':          known_dev,
        'mobile_tx_amount_copy':    mob_amt_copy,
        'session_speed_copy':       vel_copy,
        'screen_dpi_scaling':       screen_dpi,
        'battery_level_pct':        battery,
        'bluetooth_paired_count':   bluetooth,
        # Stream 3
        'distance_from_home_km':    dist_km,
        'is_vpn_or_proxy':          is_vpn,
        'account_age_days':         acc_age,
        'foreign_tx_amount_copy':   foreign_amt_copy,
        'ip_distance_anomaly_copy': dist_copy,
        'wifi_channel_freq':        wifi_freq,
        'network_mtu_size':         mtu_size,
        'avatar_file_bytes':        avatar_bytes,
    })
    df['is_fraud'] = y
    return df


if __name__ == '__main__':
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_FILENAME)
    df = create_dataset(n_samples=500, random_state=42)
    df.to_csv(out_path, index=False)
    print(f"[Dataset Created]: '{CSV_FILENAME}'")
    print(f"  * Rows      : {len(df)}")
    print(f"  * Features  : {len(df.columns) - 1} (24 feature columns + 'is_fraud' label)")
    print(f"  * Fraud rate: {df['is_fraud'].mean():.1%}")
    print(f"  * Saved to  : {out_path}")
    print("\nYou can now run the main pipeline:")
    print("    python simple_osfss_demo_2.py")
