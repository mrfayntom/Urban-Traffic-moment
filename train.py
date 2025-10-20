!pip install lightgbm --quiet

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb

tra_path = ""
df = pd.read_csv(tra_path)

df['travel_dt'] = pd.to_datetime(df['travel_date'] + ' ' + df['travel_time'], format='%d-%m-%y %H:%M', errors='coerce')
df = df.dropna(subset=['travel_dt'])

agg_df = df.groupby('ride_id').agg({
    'seat_number': 'count',
    'travel_from': 'first',
    'car_type': 'first',
    'max_capacity': 'first',
    'travel_dt': 'first'
}).rename(columns={'seat_number': 'tickets_sold'}).reset_index()

agg_df['hr'] = agg_df['travel_dt'].dt.hour
agg_df['dy_week'] = agg_df['travel_dt'].dt.dayofweek
agg_df['is_weekend'] = agg_df['dy_week'].isin([5,6]).astype(int)
agg_df['month'] = agg_df['travel_dt'].dt.month
agg_df['day'] = agg_df['travel_dt'].dt.day

agg_df['capacity_bin'] = np.where(agg_df['max_capacity'] > 20, 'bus', 'shuttle')

agg_df['demand_ratio'] = agg_df['tickets_sold'] / agg_df['max_capacity']

agg_df['ride_dt'] = agg_df['travel_dt'].dt.date
density = agg_df.groupby(['travel_from', 'ride_dt', 'hr'])['ride_id'].transform('count')
agg_df['bus_density'] = density

agg_df['is_holiday'] = 0

agg_df = pd.get_dummies(agg_df, columns=['travel_from', 'capacity_bin'], drop_first=True)

feat = ['hr', 'dy_week', 'is_weekend', 'month', 'day', 'bus_density', 'is_holiday'] + \
       [col for col in agg_df.columns if col.startswith('travel_from_') or col.startswith('capacity_bin_')] + \
       ['max_capacity']

X = agg_df[feat]
y = agg_df['demand_ratio']

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

tra_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_val, label=y_val, reference=tra_data)

params = {
    'objective': 'regression',
    'metric': 'mae',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'verbose': -1,
    'seed': 42
}

model = lgb.train(params, tra_data, num_boost_round=1000, valid_sets=[val_data], early_stopping_rounds=50, verbose_eval=50)

val_pred_ratio = model.predict(X_val, num_iteration=model.best_iteration)
val_pred_tickets = val_pred_ratio * X_val['max_capacity']
y_val_tickets = y_val * X_val['max_capacity']

mae = mean_absolute_error(y_val_tickets, val_pred_tickets)
print(f"\nValidation MAE: {mae:.4f}")

test_path = ""
test_df = pd.read_csv(test_path)

test_df['travel_dt'] = pd.to_datetime(test_df['travel_date'] + ' ' + test_df['travel_time'], format='%Y-%m-%d %H:%M', errors='coerce')

test_df['hr'] = test_df['travel_dt'].dt.hour
test_df['dy_week'] = test_df['travel_dt'].dt.dayofweek
test_df['is_weekend'] = test_df['dy_week'].isin([5,6]).astype(int)
test_df['month'] = test_df['travel_dt'].dt.month
test_df['day'] = test_df['travel_dt'].dt.day

test_df['ride_dt'] = test_df['travel_dt'].dt.date
den_test = test_df.groupby(['travel_from', 'ride_dt', 'hr'])['ride_id'].transform('count')
test_df['bus_density'] = den_test

test_df['is_holiday'] = 0

test_df['capacity_bin'] = np.where(test_df['max_capacity'] > 20, 'bus', 'shuttle')

test_df = pd.get_dummies(test_df, columns=['travel_from', 'capacity_bin'], drop_first=True)

for col in X.columns:
    if col not in test_df.columns:
        test_df[col] = 0

test_X = test_df[feat]

test_pred_ratio = model.predict(test_X, num_iteration=model.best_iteration)
test_df['predicted_tickets'] = (test_pred_ratio * test_df['max_capacity']).clip(lower=0).round().astype(int)

subm = test_df[['ride_id']].copy()
subm['number_of_ticket'] = test_df['predicted_tickets']
subm = subm.sort_values('ride_id')

sub_path = ""
subm.to_csv(sub_path, index=False)

print(f"\nSubmission saved to: {sub_path}")
print(subm.head())
