"""Per query metrics from ranks. Ranks are 1 based positions in an arm's full ranking."""

from . import config


def ks_for(n_items):
    """The k values that fit: k at most n_items."""
    return [k for k in config.KS if k <= n_items]


def ranks_of(order, wanted_positions):
    """1 based ranks of the wanted item positions in a ranking, sorted ascending."""
    rank_of = {pos: i + 1 for i, pos in enumerate(order)}
    return sorted(rank_of[p] for p in wanted_positions)


def compute_metrics(n_items, required_ranks, harmful_ranks):
    """recall, sufficiency, harm, last required rank and stale above fresh.

    harm and stale_above_fresh are None when the harmful set is empty.
    """
    if not required_ranks:
        raise ValueError("required set is empty")
    n_req = len(required_ranks)
    recall, sufficiency, harm = {}, {}, {}
    last = max(required_ranks)
    for k in ks_for(n_items):
        hit = sum(1 for r in required_ranks if r <= k)
        recall[str(k)] = hit / n_req
        sufficiency[str(k)] = 1.0 if last <= k else 0.0
        if harmful_ranks:
            harm[str(k)] = sum(1 for r in harmful_ranks if r <= k) / k
    if harmful_ranks:
        stale = min(harmful_ranks) < min(required_ranks)
        return {
            "recall": recall,
            "sufficiency": sufficiency,
            "harm": harm,
            "last_required_rank": last,
            "stale_above_fresh": stale,
        }
    return {
        "recall": recall,
        "sufficiency": sufficiency,
        "harm": None,
        "last_required_rank": last,
        "stale_above_fresh": None,
    }
