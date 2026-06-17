import pickle
from pathlib import Path

for name in ['best_model.pkl', 'scalar.pkl']:
    path = Path(name)
    with path.open('rb') as f:
        obj = pickle.load(f)
    print(name, type(obj), repr(obj)[:200])
