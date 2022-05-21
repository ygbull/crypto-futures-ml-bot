import pandas as pd
import pandas_ta as ta
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class MLStrategy:
    def __init__(self):
        self.model = None
        self.is_trained = False
        self._init_model()

    def _init_model(self):
        self.model = RandomForestClassifier(
            n_estimators=500,
            max_depth=15,
            random_state=42,
            class_weight="balanced"
        )

    def prepare_data(self, df):
        df = df.copy()

        try:
            df['EMA_200'] = ta.ema(df['close'], length=200)
            df['RSI'] = ta.rsi(df['close'], length=14)
            df['ATR'] = ta.atr(df['high'], df['low'], df['close'], length=14)

            # Bollinger Bands
            bbands = ta.bbands(df['close'], length=20, std=2)
            if bbands is None or bbands.empty:
                print("⚠️ BBANDS Calculation Failed")
                return pd.DataFrame()

            width_cols = [c for c in bbands.columns if c.startswith('BBB')]
            pct_cols = [c for c in bbands.columns if c.startswith('BBP')]

            if not width_cols or not pct_cols:
                print("⚠️ BBANDS Columns Missing")
                return pd.DataFrame()

            df['BB_Pct'] = bbands[pct_cols[0]]
            df['BB_Width'] = bbands[width_cols[0]]

            # ADX
            adx_df = ta.adx(df['high'], df['low'], df['close'], length=14)
            if adx_df is None or adx_df.empty:
                print("⚠️ ADX Calculation Failed")
                return pd.DataFrame()

            adx_cols = [c for c in adx_df.columns if c.startswith('ADX')]
            if not adx_cols:
                print("⚠️ ADX Columns Missing")
                return pd.DataFrame()

            df['ADX_14'] = adx_df[adx_cols[0]]

            # Features
            df['RSI_Lag1'] = df['RSI'].shift(1)
            df['Price_Change'] = df['close'].pct_change()
            df['BB_Width_MA'] = ta.sma(df['BB_Width'], length=50)
            df['Is_Squeeze'] = (df['BB_Width'] < df['BB_Width_MA']).astype(int)
            df['Dist_EMA'] = (df['close'] - df['EMA_200']) / df['EMA_200']

        except Exception as e:
            print(f"⚠️ Indicator Error: {e}")
            return pd.DataFrame()

        return df.dropna()

    def train_model(self, df):
        print(f"🧠 Training High-Performance Model on {len(df)} candles...")
        self._init_model()

        data = self.prepare_data(df)
        if data.empty:
            print("⚠️ Training skipped: No data after processing.")
            return

        # Target
        future_close = data['close'].shift(-12)
        data['target'] = (future_close > (data['close'] + (1.2 * data['ATR']))).astype(int)
        data = data.dropna()

        # Debug Win Rate
        pos_rate = data['target'].mean()
        print(f"   🎯 Win Rate in Data: {pos_rate:.2%}")

        features = [
            'RSI', 'RSI_Lag1', 'Price_Change',
            'ADX_14', 'ATR', 'Dist_EMA',
            'BB_Pct', 'BB_Width', 'Is_Squeeze'
        ]

        if len(data) > 500:
            self.model.fit(data[features], data['target'])
            self.is_trained = True

            importances = dict(zip(features, self.model.feature_importances_))
            top_feat = max(importances, key=importances.get)
            print(f"✅ Trained. Top Feature: {top_feat} ({importances[top_feat]:.2f})")
        else:
            print(f"⚠️ Not enough data ({len(data)} samples).")

    def get_signal(self, df, confidence_threshold=0.60):
        if not self.is_trained:
            self.train_model(df)

        if not self.is_trained:
            return {'signal': 'HOLD', 'atr': 0.0, 'prob': 0.0, 'reason': 'Model Untrained'}

        df_processed = self.prepare_data(df)

        if df_processed.empty:
            return {'signal': 'HOLD', 'atr': 0.0, 'prob': 0.0, 'reason': 'Data Error'}

        last_row = df_processed.iloc[-1]
        current_atr = last_row['ATR']

        response = {'signal': 'HOLD', 'atr': current_atr, 'prob': 0.0, 'reason': 'Waiting'}

        feature_cols = [
            'RSI', 'RSI_Lag1', 'Price_Change',
            'ADX_14', 'ATR', 'Dist_EMA',
            'BB_Pct', 'BB_Width', 'Is_Squeeze'
        ]

        try:
            features = df_processed.iloc[[-1]][feature_cols]
            win_prob = self.model.predict_proba(features)[0][1]
            response['prob'] = win_prob
        except Exception as e:
            return {'signal': 'HOLD', 'atr': current_atr, 'prob': 0.0, 'reason': f"Prediction Error: {e}"}

        # --- Threshold Logic (REFINED) ---
        dist_ema = last_row['Dist_EMA']

        # Log distance for sanity check
        # e.g. Dist=-0.02 means price is 2% below EMA
        print(f"   📏 Dist_EMA={dist_ema:.4f}")

        final_threshold = confidence_threshold

        # Only punish if we are DEEP in downtrend (more than 0.5% below EMA)
        # This allows buying "early reversals" without full penalty
        if dist_ema < -0.005:
            final_threshold = confidence_threshold + 0.05
            response['reason'] = f"Deep Downtrend ({win_prob:.2f}/{final_threshold})"
        else:
            response['reason'] = f"Normal Check ({win_prob:.2f}/{final_threshold})"

        if win_prob >= final_threshold:
            response['signal'] = 'BUY'
            response['reason'] = f"High Confidence ({win_prob:.2f})"
            if last_row['Is_Squeeze']:
                response['reason'] += " + BB Squeeze!"

        return response