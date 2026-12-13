import math


def estimate_cost(stats, pricing, *, complete=True):
    fields = ('input_tokens', 'output_tokens', 'cached_input_tokens', 'embedding_input_tokens')
    if any(type(stats.get(key)) is not int or stats[key] < 0 for key in fields):
        return {'currency': pricing['currency'], 'amount': None,
                'complete': False, 'reason': 'usage_unavailable'}
    incoming, outgoing, cached, embedded = (stats[key] for key in fields)
    if cached > incoming:
        raise ValueError('Cached tokens exceed input')
    amount = (
        (incoming - cached) * pricing['input_per_million']
        + cached * pricing['cached_input_per_million']
        + outgoing * pricing['output_per_million']
        + embedded * pricing['embedding_input_per_million']
    ) / 1_000_000
    return {'currency': pricing['currency'], 'amount': amount,
            'complete': complete, 'is_lower_bound': not complete,
            'source': pricing['source'], 'checked_on': pricing['checked_on']}


def percentile(values, probability):
    # Nearest rank; missing observations are excluded, never replaced by 0.
    present = sorted(value for value in values if value is not None)
    if not present:
        return None
    return present[max(0, math.ceil(probability * len(present)) - 1)]


def summarize_load(rows, wall_seconds):
    successes = [row for row in rows if row.get('state') == 'completed' and row.get('answer', '').strip()]
    return {
        'requests': len(rows), 'successes': len(successes),
        'errors': len(rows) - len(successes),
        'success_rate': len(successes) / len(rows) if rows else None,
        'wall_seconds': wall_seconds,
        'throughput_per_second': len(rows) / wall_seconds if wall_seconds > 0 else None,
        'first_text_p50_ms': percentile([r.get('observed_first_text_ms') for r in rows], .5),
        'first_text_p95_ms': percentile([r.get('observed_first_text_ms') for r in rows], .95),
        'duration_p50_ms': percentile([r.get('observed_duration_ms') for r in rows], .5),
        'duration_p95_ms': percentile([r.get('observed_duration_ms') for r in rows], .95),
        'percentile_method': 'nearest_rank; missing TTFT excluded; all terminal durations included',
        'p95_limitation': '30 requests provide an uncertain tail estimate; no population p95 guarantee',
    }
