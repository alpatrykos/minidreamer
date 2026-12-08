"""Budget arithmetic; no provider calls."""
import math
import shutil
from .spec import BudgetPolicy, BudgetPlan


def plan(policy, *, hourly_usd, expected_minutes, wall_time_factor=1.0,
         balance_usd=None, max_hourly_usd=None, allow_zero_hourly=False, prices_as_of=None,
         price_source='declared'):
    policy.validate()
    from .validation import validate_price_date
    if prices_as_of is not None:
        validate_price_date(prices_as_of)
    if price_source not in ('declared', 'observed', 'fallback'):
        raise ValueError('invalid price source')
    def number(value, name, minimum=0):
        if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
            raise ValueError(f'invalid {name}')
    number(wall_time_factor, 'wall_time_factor')
    if wall_time_factor == 0:
        raise ValueError('wall_time_factor must be positive')
    for value, name in ((expected_minutes, 'expected_minutes'), (balance_usd, 'balance_usd'),
                        (max_hourly_usd, 'max_hourly_usd')):
        if value is not None:
            number(value, name)
    balance = balance_usd if balance_usd is not None else policy.assumed_balance_usd
    if type(hourly_usd) not in (int, float) or not math.isfinite(hourly_usd) or hourly_usd < 0:
        return BudgetPlan(0.0, 0, 0, 0, None, balance, 'invalid hourly rate', prices_as_of, price_source)
    # Paid providers historically reject zero quotes. A zero-dollar policy or
    # an explicitly free provider opts into wall-clock-only accounting.
    if hourly_usd == 0 and not allow_zero_hourly and policy.max_run_usd != 0:
        return BudgetPlan(0.0, 0, 0, 0, None, balance, 'invalid hourly rate', prices_as_of, price_source)
    ttl = policy.max_wall_minutes if hourly_usd == 0 else min(policy.max_wall_minutes, policy.max_run_usd / hourly_usd * 60)
    stop = ttl - policy.sync_reserve_minutes - policy.setup_budget_minutes
    worst = hourly_usd * ttl / 60
    typical = None if expected_minutes is None else expected_minutes * wall_time_factor
    expected = None if typical is None else hourly_usd * (typical + policy.setup_budget_minutes) / 60
    refusal = None
    if max_hourly_usd is not None and hourly_usd > max_hourly_usd:
        refusal = 'hourly price ceiling exceeded'
    elif stop <= 0:
        refusal = 'no job time after setup and sync reserves' if policy.setup_budget_minutes else 'no job time after sync reserve'
    elif typical is not None and typical * policy.worst_case_wall_time_factor + policy.setup_budget_minutes + policy.sync_reserve_minutes > ttl:
        refusal = ('expected duration exceeds TTL' if policy.worst_case_wall_time_factor == 1 and not policy.setup_budget_minutes
                   else 'worst-case duration exceeds TTL')
    elif worst > 0 and balance is None and policy.on_unknown_balance == 'abort':
        refusal = 'unknown balance'
    elif worst > 0 and balance is not None and balance - worst < policy.min_balance_reserve_usd:
        refusal = 'insufficient balance reserve'
    return BudgetPlan(hourly_usd, ttl, max(0.0, stop), worst, expected, balance, refusal, prices_as_of, price_source)


def check_local_disk_preflight(path, *, estimate_gb, safety_factor=1.25, local_min_free_gb=5,
                               disk_usage=shutil.disk_usage):
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in (estimate_gb, safety_factor, local_min_free_gb)):
        raise ValueError('invalid disk estimate')
    return disk_usage(path).free / 1e9 >= estimate_gb * safety_factor + local_min_free_gb
