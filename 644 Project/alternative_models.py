"""
Alternative (non-Bayesian) models of how observers infer A's preference, compared
against the Bayesian inverse-planning model in inferred_preference_model.py.

The observer only ever knows the CONDITION of K and W (3 x 3), never exact numbers.
All models output a preference index in [-1, 1]:  +1 = A prefers brownie, -1 = cupcake.

  M1  Choice as preference:  pref = choice
  M2  Heuristic:             pref = clip( choice + gamma * s_W * k , -1, 1 )
  M3  Bayesian:              pref = P(A prefers brownie | d,K,W) - P(A prefers cupcake | d,K,W)
                             (W marginalised uniformly within its condition;
                              two W parametrisations: w_A + w_B = 1, or w_A fixed at 1)

  choice  = (#brownies A keeps - #cupcakes A keeps) / n                in [-1, 1]
  k       = A's knowledge of B's preference (K condition)
              +1  A knows B prefers brownie
              -1  A knows B prefers cupcake
               0  A doesn't know
  s_W     = how much the observer discounts A's choice for B's sake (W condition)
               0  A cares more about self   -> A chose for self, no correction
             0.5  A cares equally            -> half correction
               1  A cares more about B       -> full correction
  gamma   = strength of the social correction (the heuristic's one free parameter)

The heuristic is Kelley's (1972) discounting / augmentation principle:
  giving B what B likes             -> discount it as evidence about A's own taste
  keeping what B likes despite care -> augment it
"""
import numpy as np
from inferred_preference_model import (
    DEFAULT_BOX,
    DEFAULT_KEEP,
    W_CONDITIONS,
    expected_ratings,
    posterior,
    summarize,
)

K_CONDITIONS = ("unknown", "B prefers brownie", "B prefers cupcake")
K_CODE = {"unknown": 0.0, "B prefers brownie": 1.0, "B prefers cupcake": -1.0}
S_W = {"A cares more about self": 0.0, "A cares equally": 0.5, "A cares more about B": 1.0}
MODEL_NAMES = ("bayes", "heuristic", "choice")


def choice_score(d, keep=None):
    x, y = d
    keep = x + y if keep is None else keep
    if x + y != keep:
        raise ValueError(f"decision {d} does not contain keep={keep} items")
    return (x - y) / keep


def choice_model(d, K, W, keep=None):
    """M1: what A keeps is what A likes."""
    return choice_score(d, keep)


def heuristic_model(d, K, W, gamma=0.5, keep=None):
    """M2: choice, shifted toward B's liked item by gamma * s_W * k."""
    return float(np.clip(choice_score(d, keep) + gamma * S_W[W] * K_CODE[K], -1, 1))


def bayes_model(d, K, W, norm="sum1", **kw):
    """M3: Bayesian inverse planning. norm='sum1' (w_A + w_B = 1) or 'fixA' (w_A = 1)."""
    return summarize(posterior(d, K=K, W=W, norm=norm, **kw))["pref_index"]


def preference_ratings(preference):
    """Map a preference index in [-1, 1] to complementary 0-100 ratings."""
    return np.array([50 + 50 * preference, 50 - 50 * preference])


def model_ratings(d, K, W, model, box=DEFAULT_BOX, keep=DEFAULT_KEEP,
                  beta=10.0, rho=(4, 2), projection=0.0, norm="sum1",
                  gamma=0.5):
    """Return one model's noise-free (brownie, cupcake) rating prediction."""
    if model == "bayes":
        post = posterior(d, box=box, k=keep, K=K, W=W, beta=beta,
                         rho=rho, projection=projection, norm=norm)
        return expected_ratings(post)
    if model == "heuristic":
        return preference_ratings(heuristic_model(d, K, W, gamma=gamma, keep=keep))
    if model == "choice":
        return preference_ratings(choice_model(d, K, W, keep=keep))
    raise ValueError(f"model must be one of {MODEL_NAMES}, got {model!r}")
