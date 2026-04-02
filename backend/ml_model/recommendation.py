import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression
import os

# Load dataset
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, '..', 'dataset', 'cars.csv')

df = pd.read_csv(DATASET_PATH)

# Fix non-numeric fields
df['mileage'] = pd.to_numeric(df['mileage'], errors='coerce').fillna(0)
df['engine']  = pd.to_numeric(df['engine'],  errors='coerce').fillna(0)

# ─── Feature Engineering ───────────────────────────────────────────────────────
categorical_cols = ['fuel_type', 'transmission', 'body_type', 'brand']
numerical_cols   = ['price', 'mileage', 'engine', 'seats', 'rating']

le = LabelEncoder()
df_encoded = df.copy()
for col in categorical_cols:
    df_encoded[col + '_enc'] = le.fit_transform(df_encoded[col].astype(str))

scaler = MinMaxScaler()
df_encoded[numerical_cols] = scaler.fit_transform(df_encoded[numerical_cols])

feature_cols = [c + '_enc' for c in categorical_cols] + numerical_cols
X = df_encoded[feature_cols].fillna(0).values

# ─── KNN Model ─────────────────────────────────────────────────────────────────
knn = NearestNeighbors(n_neighbors=6, metric='cosine')
knn.fit(X)

# ─── Cosine Similarity Matrix ──────────────────────────────────────────────────
cosine_sim = cosine_similarity(X)


def get_recommendations(budget: float, fuel_type: str, transmission: str,
                         body_type: str, seats: int, top_n: int = 5) -> list:
    """Content-based filtering + KNN hybrid recommendation."""
    # Filter by budget (±40% tolerance)
    budget_min = budget * 0.6
    budget_max = budget * 1.4
    candidates = df[
        (df['price'] >= budget_min) &
        (df['price'] <= budget_max)
    ].copy()

    # Soft filter by fuel type
    if fuel_type and fuel_type.lower() != 'any':
        pref = candidates[candidates['fuel_type'].str.lower() == fuel_type.lower()]
        candidates = pref if len(pref) > 0 else candidates

    # Soft filter by transmission
    if transmission and transmission.lower() != 'any':
        pref = candidates[candidates['transmission'].str.lower() == transmission.lower()]
        candidates = pref if len(pref) > 0 else candidates

    # Soft filter by body type
    if body_type and body_type.lower() != 'any':
        pref = candidates[candidates['body_type'].str.lower() == body_type.lower()]
        candidates = pref if len(pref) > 0 else candidates

    # Soft filter by seats
    if seats:
        pref = candidates[candidates['seats'] >= seats]
        candidates = pref if len(pref) > 0 else candidates

    # If too few, relax filters
    if len(candidates) < top_n:
        budget_min2 = budget * 0.4
        budget_max2 = budget * 1.8
        candidates = df[(df['price'] >= budget_min2) & (df['price'] <= budget_max2)]
        if len(candidates) < top_n:
            candidates = df.copy()

    # Score candidates using cosine similarity on a virtual query vector
    query_df = pd.DataFrame([{
        'fuel_type': fuel_type,
        'transmission': transmission,
        'body_type': body_type,
        'brand': '',
        'price': budget,
        'mileage': 18.0,
        'engine': 1500,
        'seats': seats,
        'rating': 4.5,
    }])

    query_enc = query_df.copy()
    for col in categorical_cols:
        try:
            query_enc[col + '_enc'] = le.fit_transform(
                pd.concat([df[col], query_df[col]], ignore_index=True)
            )[-1:]
        except Exception:
            query_enc[col + '_enc'] = 0

    query_enc['price']  = (budget - df['price'].min()) / (df['price'].max() - df['price'].min() + 1)
    query_enc['mileage'] = 0.5
    query_enc['engine']  = 0.4
    query_enc['seats']   = (seats - df['seats'].min()) / (df['seats'].max() - df['seats'].min() + 1)
    query_enc['rating']  = 0.8

    q_vec = query_enc[[c + '_enc' for c in categorical_cols] + numerical_cols].fillna(0).values

    # Compute similarity for candidates
    cand_indices = candidates.index.tolist()
    cand_vecs = X[cand_indices]
    sims = cosine_similarity(q_vec, cand_vecs)[0]

    top_idx = np.argsort(sims)[::-1][:top_n]
    result_rows = candidates.iloc[top_idx]

    results = []
    for _, row in result_rows.iterrows():
        results.append({
            'car_name':     row['car_name'],
            'brand':        row['brand'],
            'price':        int(row['price']),
            'fuel_type':    row['fuel_type'],
            'mileage':      float(row['mileage']) if row['fuel_type'] != 'Electric' else 0,
            'engine':       int(row['engine']) if row['fuel_type'] != 'Electric' else 0,
            'transmission': row['transmission'],
            'seats':        int(row['seats']),
            'body_type':    row['body_type'],
            'rating':       float(row['rating']),
        })

    return results


def predict_price(fuel_type: str, transmission: str, body_type: str,
                  mileage: float, seats: int, engine: int) -> int:
    """Linear Regression price prediction."""
    df2 = df.copy()
    for col in categorical_cols:
        df2[col + '_enc'] = LabelEncoder().fit_transform(df2[col].astype(str))

    features = ['fuel_type_enc', 'transmission_enc', 'body_type_enc', 'mileage', 'seats', 'engine']
    X_lr = df2[features].fillna(0).values
    y_lr = df2['price'].values

    model = LinearRegression()
    model.fit(X_lr, y_lr)

    # Encode query
    q = {
        'fuel_type_enc':     LabelEncoder().fit_transform([fuel_type] + df2['fuel_type'].tolist())[0],
        'transmission_enc':  LabelEncoder().fit_transform([transmission] + df2['transmission'].tolist())[0],
        'body_type_enc':     LabelEncoder().fit_transform([body_type] + df2['body_type'].tolist())[0],
        'mileage':           mileage,
        'seats':             seats,
        'engine':            engine,
    }
    q_vec = np.array([[q[f] for f in features]])
    predicted = model.predict(q_vec)[0]
    return max(300000, int(predicted))


def compare_cars(car1_name: str, car2_name: str) -> dict:
    """Return comparison dict for two cars."""
    c1 = df[df['car_name'].str.lower() == car1_name.lower()]
    c2 = df[df['car_name'].str.lower() == car2_name.lower()]

    if c1.empty or c2.empty:
        return {'error': 'One or both cars not found'}

    def row_to_dict(row):
        return {
            'car_name':     row['car_name'],
            'brand':        row['brand'],
            'price':        int(row['price']),
            'fuel_type':    row['fuel_type'],
            'mileage':      float(row['mileage']),
            'engine':       int(row['engine']),
            'transmission': row['transmission'],
            'seats':        int(row['seats']),
            'body_type':    row['body_type'],
            'rating':       float(row['rating']),
        }

    return {
        'car1': row_to_dict(c1.iloc[0]),
        'car2': row_to_dict(c2.iloc[0]),
    }


def get_all_cars() -> list:
    return df[['car_name', 'brand', 'price', 'fuel_type', 'body_type', 'transmission', 'seats', 'rating', 'mileage']].to_dict(orient='records')


def get_car_names() -> list:
    return df['car_name'].tolist()


if __name__ == '__main__':
    recs = get_recommendations(1000000, 'Petrol', 'Manual', 'SUV', 5)
    print("Recommendations:", recs)
