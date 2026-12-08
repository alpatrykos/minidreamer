"""The bundled workload uses two independent jobs and a single offline setup."""
from dataclasses import replace
from pathlib import Path

from .artifacts import essential_policy
from .security import SecurityPolicy
from .spec import (ArtifactClass, BudgetPolicy, FallbackPolicy, JobSpec, PackSpec,
                   RemoteLayout, ResourceRung, RunSpec)


def smoke_spec(output):
    classes = (ArtifactClass('telemetry', ('train.log', 'logs/*')),
               ArtifactClass('final', ('result.json',)), ArtifactClass('replay', ('replay/*',)))
    return RunSpec(
        'smoke', 'cloudpack', 'fake', {}, 'local', FallbackPolicy('LOCAL', 0, (ResourceRung('Cloudpack Test GPU',
            declared_hourly_usd=0),)), BudgetPolicy(1, 0, sync_reserve_minutes=0.1, setup_budget_minutes=0.4),
        PackSpec(tuple(JobSpec(name, ('smoke-job', '{job_dir}')) for name in ('alpha', 'beta')),
                 setup=(('smoke-setup',),), expected_minutes=0.1),
        replace(essential_policy(classes), estimate_gb_per_job=0.001, local_min_free_gb=0, remote_min_free_gb=0),
        SecurityPolicy(), RemoteLayout('/workspace', '/workspace/smoke'), Path(__file__).parent, output)
