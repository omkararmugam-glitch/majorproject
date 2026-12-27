"""Project rule: deterministic given the same inputs. The forest is the one model whose stock sklearn
prediction is not bit-reproducible under n_jobs=-1."""
import numpy as np


def test_random_forest_prediction_is_bit_identical_across_fits():
    from src.models import DeterministicRandomForest, model_registry
    rng = np.random.default_rng(0)
    X, Xt = rng.normal(size=(4000, 6)), rng.normal(size=(800, 6))
    y = X @ rng.normal(size=6) + rng.normal(size=4000)
    preds = [DeterministicRandomForest(n_estimators=60, n_jobs=-1, random_state=42).fit(X, y).predict(Xt)
             for _ in range(3)]
    assert all(np.array_equal(preds[0], p) for p in preds[1:])
    factory, _ = model_registry("conditional")["random_forest"]
    assert isinstance(factory(), DeterministicRandomForest)

def test_small_batch_forest_predictions_match_parallel_batch_exactly():
    import numpy as np
    from src.models import DeterministicRandomForest
    rng=np.random.default_rng(7)
    x=rng.normal(size=(100,4))
    y=x[:,0]*4 + x[:,1]
    model=DeterministicRandomForest(n_estimators=20,n_jobs=2,random_state=7).fit(x,y)
    full=model.predict(x[:64])
    small=model.predict(x[:16])
    np.testing.assert_array_equal(small,full[:16])
